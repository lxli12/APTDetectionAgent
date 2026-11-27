"""进程内调试日志配置；调查事件由独立轨迹写入器管理。"""

from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
from queue import Queue
import logging
import re
import traceback



class SecretFilter(logging.Filter):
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


def configure_logging(*, console_level=logging.INFO):
    logger = logging.getLogger("apt_detection_agent")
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


def detach_file_handler(handler):
    logging.getLogger("apt_detection_agent").removeHandler(handler)
    handler._listener.stop()
    handler._sink.close()
    handler.close()
