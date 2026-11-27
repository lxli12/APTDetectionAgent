"""类型化 Agent CLI；命令层只合并配置、装配依赖和调用运行入口。"""


from pathlib import Path
from typing import Annotated

import typer

from apt_detection_agent.agent.commands import run_agent
from apt_detection_agent.agent.configuration import freeze_runtime, load_runtime
from apt_detection_agent.environment.event_store import export_readable
from storage import resolve_root_paths

app = typer.Typer(add_completion=False)
export_app = typer.Typer(add_completion=False)


@app.command()
def run(
    config: Annotated[
        list[Path], typer.Option("--config", dir_okay=False)
    ],
    output: Annotated[Path, typer.Option("--output")],
    resume: Annotated[bool, typer.Option("--resume")] = False,
    overrides: Annotated[list[str] | None, typer.Option("--set")] = None,
):

    config, output = resolve_root_paths((config, output))
    resolved = load_runtime(config, overrides or ())
    frozen = freeze_runtime(resolved, output, resume)
    run_agent(frozen, output, resume)


@export_app.command()
def export(
    episode: Annotated[Path, typer.Argument(file_okay=False)],
    output: Annotated[Path | None, typer.Option("--output")] = None,
):
    episode, output = resolve_root_paths((episode, output))
    typer.echo(str(export_readable(episode, output)))
