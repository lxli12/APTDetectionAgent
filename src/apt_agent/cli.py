"""类型化 Agent CLI；命令层只合并配置、装配依赖和调用运行入口。"""

from pathlib import Path
from typing import Annotated

import typer

from apt_agent.configuration import load_runtime, freeze_runtime
from env.event_store import export_readable

app = typer.Typer(add_completion=False)
export_app = typer.Typer(add_completion=False)


@app.command()
def run(
    config: Annotated[
        list[Path], typer.Option("--config", exists=True, dir_okay=False)
    ],
    output: Annotated[Path, typer.Option("--output")],
    resume: Annotated[bool, typer.Option("--resume")] = False,
    resume_repair_from: Annotated[
        str | None,
        typer.Option(
            "--resume-repair-from",
            help="Explicitly accept repaired code from this saved implementation hash; other identities remain strict.",
        ),
    ] = None,
    overrides: Annotated[list[str] | None, typer.Option("--set")] = None,
):
    from apt_agent.commands import run_agent

    resolved = load_runtime(config, overrides or ())
    frozen = freeze_runtime(resolved, output, resume)
    run_agent(frozen, output, resume, resume_repair_from)


@export_app.command()
def export(
    episode: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    output: Annotated[Path | None, typer.Option("--output")] = None,
):
    typer.echo(str(export_readable(episode, output)))
