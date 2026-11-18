"""调查记忆的公共入口。"""

# 模块关系：包入口：声明本包职责与必要的公开导出；具体业务逻辑由同目录实现模块承担。

from .controller import MemoryController

__all__ = ["MemoryController"]
