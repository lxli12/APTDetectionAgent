"""类型化 Agent CLI；命令层只合并配置、装配依赖和调用运行入口。"""

# 模块关系：类型化 Agent CLI；命令层只合并配置、装配依赖和调用运行入口。

from pathlib import Path
from typing import Annotated

import typer

from apt_agent.commands import run_agent
from apt_agent.configuration import freeze_runtime, load_runtime
from env.event_store import export_readable
from storage import resolve_root_paths

app = typer.Typer(add_completion=False)
export_app = typer.Typer(add_completion=False)


# 用途：合并命令行配置与覆盖值，冻结有效配置后执行 Agent。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       output：本阶段的输出位置。
#       resume：是否在同一输出目录从已提交检查点恢复；默认 False。
#       overrides：命令行 dotted.path=value 覆盖项，按顺序覆盖配置；默认 None。
# 返回：None；具体状态／文件更新见下方执行步骤。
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


# 用途：把运行目录中的原始事件导出为人读轨迹，并打印导出位置。
# 输入：episode：已保存的单次调查运行目录。
#       output：本阶段的输出位置；默认 None。
# 返回：None；具体状态／文件更新见下方执行步骤。
@export_app.command()
def export(
    episode: Annotated[Path, typer.Argument(file_okay=False)],
    output: Annotated[Path | None, typer.Option("--output")] = None,
):
    episode, output = resolve_root_paths((episode, output))
    typer.echo(str(export_readable(episode, output)))
