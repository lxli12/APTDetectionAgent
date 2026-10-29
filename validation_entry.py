"""TEMP-EXPERIMENT: bounded diagnostic wrapper, never a stream completion claim."""

import argparse, json, pathlib, time
import yaml
from apt_agent.factory import get_model, get_environment, get_agent
from apt_agent.logging import attach_file_handler, detach_file_handler
from env.schemas import EpisodeTask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--window-goal", type=int, required=True)
    a = p.parse_args()
    config = yaml.safe_load(pathlib.Path(a.config).read_text())
    task = EpisodeTask.model_validate(config["task"])
    policy, builder = get_model(config)
    env = get_environment(config["environment"], task)
    handler = attach_file_handler(pathlib.Path(a.output) / "logs/debug.log")
    agent = get_agent(
        config, env=env, policy=policy, output=pathlib.Path(a.output), builder=builder
    )
    started = time.time()
    try:
        agent.reset(task, resume=True)
        initial = env.observe()["window"]["release_sequence"]
        goal = a.window_goal
        if goal < initial:
            raise ValueError("validation goal precedes the durable frontier")
        while not env.done:
            obs = env.observe()
            window = obs.get("window")
            if window and window["release_sequence"] >= goal:
                env.stop("validation_window_limit")
                agent._save_checkpoint(agent.state)
                break
            agent.step()
        result = agent.finish()
        summary = {
            "source_window": initial,
            "window_advance_goal": goal,
            "termination_reason": env.reason,
            "elapsed_seconds": time.time() - started,
            "output": a.output,
            "context_budget": builder.token_budget,
            "note": "Diagnostic limit is not stream_exhausted. Original frozen task, resources and budgets retained.",
        }
        pathlib.Path(a.output).mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.output).joinpath("validation-result.json").write_text(
            json.dumps(summary, indent=2)
        )
        print(json.dumps(summary))
    finally:
        agent.close()
        detach_file_handler(handler)
