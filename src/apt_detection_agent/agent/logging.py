"""进程内调试日志配置；调查事件由独立轨迹写入器管理。"""

import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
from queue import Queue
import re
import traceback


class SecretFilter(logging.Filter):
    """对调试日志及异常堆栈统一隐藏授权和凭据字段。"""

    def filter(self, record):
        """格式化并净化日志消息，避免原参数再次暴露敏感内容。"""
        message = record.getMessage()
        if record.exc_info:
            message += "\n" + "".join(traceback.format_exception(*record.exc_info))
            record.exc_info = None
            record.exc_text = None
        message = re.sub(r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+)?\S+", r"\1[REDACTED]", message)
        message = re.sub(r"(?i)((?:api_key|password|access_token|refresh_token|auth_token)\s*[:=]\s*)\S+", r"\1[REDACTED]", message)
        message = re.sub(r"(?i)(\btoken\s*[:=]\s*)(\S+)", lambda match: match[0] if re.fullmatch(r"\d+(?:/\d+)?", match[2]) else match[1] + "[REDACTED]", message)
        record.msg, record.args = message, ()
        return True


def configure_logging(*, console_level=logging.INFO):
    """复用进程控制台处理器并设置日志级别。"""
    logger = logging.getLogger("apt_detection_agent")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handler = next((h for h in logger.handlers if getattr(h, "_apt_console", False)), None)
    if handler is None:
        handler = logging.StreamHandler()
        handler._apt_console = True
        handler.addFilter(SecretFilter())
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(handler)
    handler.setLevel(console_level)
    return logger


def attach_file_handler(path, *, level=logging.DEBUG, max_bytes=10_000_000, backup_count=3):
    """动态挂载实验文件；同一路径不会重复注册，调用者负责 detach。"""
    logger = configure_logging()
    path = Path(path).resolve()
    for handler in logger.handlers:
        if getattr(handler, "baseFilename", None) == str(path):
            return handler
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
    handler.setLevel(level)
    handler.addFilter(SecretFilter())
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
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
    """移除文件队列处理器，等待写入结束并关闭文件。"""
    logging.getLogger("apt_detection_agent").removeHandler(handler)
    handler._listener.stop()
    handler._sink.close()
    handler.close()
