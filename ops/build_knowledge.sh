#!/usr/bin/env bash
# 将全部命令行参数转发给已安装的离线知识准备模块。
set -euo pipefail

# PYTHON 可指定已安装本项目的环境；exec 保留退出码和信号传递。
exec "${PYTHON:-python3}" -m main knowledge "$@"
