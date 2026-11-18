"""进程内调试日志配置；调查事件由独立轨迹写入器管理。"""

# 模块关系：进程内调试日志配置；调查事件由独立轨迹写入器管理。

from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
from queue import Queue
import logging
import re
import traceback


# 类型职责：对日志正文与异常文本做凭据脱敏，避免连接秘密进入人读日志。
class SecretFilter(logging.Filter):
    # 用途：过滤日志中的凭据并整理异常文本，允许脱敏后的日志继续输出。
    # 输入：record：当前处理的一条记录或序列元素。
    # 返回：True。
    def filter(self, record):
        message = record.getMessage()
        if record.exc_info:
            message += "\n" + "".join(traceback.format_exception(*record.exc_info))
            record.exc_info = None
            record.exc_text = None
        message = re.sub(
            r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+)?\S+", r"\1[REDACTED]", message
        )
        message = re.sub(
            r"(?i)((?:api_key|password|token)\s*[:=]\s*)\S+", r"\1[REDACTED]", message
        )
        record.msg, record.args = message, ()
        return True


# 用途：配置日志级别和终端输出样式，供各 CLI 统一使用。
# 输入：console_level：日志输出等级；默认 logging.INFO。
# 返回：logger。
def configure_logging(*, console_level=logging.INFO):
    logger = logging.getLogger("apt_agent")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handler = next(
        (h for h in logger.handlers if getattr(h, "_apt_console", False)), None
    )
    if handler is None:
        handler = logging.StreamHandler()
        handler._apt_console = True
        handler.addFilter(SecretFilter())
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(handler)
    handler.setLevel(console_level)
    return logger


# 输入：path：待读取、写入或核验的路径。
#       level：日志输出等级；默认 logging.DEBUG。
#       max_bytes：单个日志文件或 RPC 报文的字节上限；默认 10000000。
#       backup_count：滚动日志保留的备份文件数；默认 3。
# 返回：handler。
def attach_file_handler(
    path, *, level=logging.DEBUG, max_bytes=10_000_000, backup_count=3
):
    """动态挂载实验文件；同一路径不会重复注册，调用者负责 detach。"""
    logger = configure_logging()
    path = Path(path).resolve()
    for handler in logger.handlers:
        if getattr(handler, "baseFilename", None) == str(path):
            return handler
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
    )
    handler.setLevel(level)
    handler.addFilter(SecretFilter())
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    queue = Queue()
    sink = handler
    handler = QueueHandler(queue)
    handler.baseFilename = str(path)
    handler.setLevel(level)
    handler.addFilter(SecretFilter())
    handler._listener = QueueListener(queue, sink, respect_handler_level=True)
    handler._sink = sink
    handler._listener.start()
    logger.addHandler(handler)
    return handler


# 用途：从日志器移除并关闭指定文件处理器，避免下次运行重复写日志。
# 输入：handler：日志文件处理器。
# 返回：None；具体状态／文件更新见下方执行步骤。
def detach_file_handler(handler):
    logging.getLogger("apt_agent").removeHandler(handler)
    handler._listener.stop()
    handler._sink.close()
    handler.close()
