"""进程内调试日志配置；调查事件由独立轨迹写入器管理。"""

import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
from queue import Queue
import re
import sys
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

from apt_detection_agent.utils.configuration import agent_defaults


LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class ProgressFormatter(logging.Formatter):
    """按配置时区显示本地进度时间，不改变调查事件的UTC边界。"""

    def __init__(self, *args, **kwargs):
        """在处理器装配时读取一次进度时区。"""
        super().__init__(*args, **kwargs)
        self.timezone = ZoneInfo(agent_defaults()["progress"]["timezone"])

    def formatTime(self, record, datefmt=None):
        """使用记录实际创建时间和进度时区格式化日期。"""
        return datetime.fromtimestamp(record.created, self.timezone).strftime(datefmt or LOG_DATE_FORMAT)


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
        handler.setFormatter(ProgressFormatter("%(asctime)s %(message)s", datefmt=LOG_DATE_FORMAT))
        logger.addHandler(handler)
    handler.setLevel(console_level)
    return logger


def attach_file_handler(path, *, level=logging.DEBUG, max_bytes=10_000_000, backup_count=3, logger_name="apt_detection_agent"):
    """动态挂载实验文件；同一路径不会重复注册，调用者负责 detach。"""
    configure_logging()
    logger = logging.getLogger(logger_name)
    path = Path(path).resolve()
    for handler in logger.handlers:
        if getattr(handler, "baseFilename", None) == str(path):
            return handler
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
    handler.setLevel(level)
    handler.addFilter(SecretFilter())
    handler.setFormatter(ProgressFormatter("%(asctime)s %(levelname)s %(name)s %(message)s", datefmt=LOG_DATE_FORMAT))
    queue = Queue()
    sink = handler
    handler = QueueHandler(queue)
    handler.baseFilename = str(path)
    handler._apt_logger_name = logger_name
    handler.setLevel(level)
    handler.addFilter(SecretFilter())
    handler._listener = QueueListener(queue, sink, respect_handler_level=True)
    handler._sink = sink
    handler._listener.start()
    logger.addHandler(handler)
    return handler


def detach_file_handler(handler):
    """移除文件队列处理器，等待写入结束并关闭文件。"""
    logging.getLogger(handler._apt_logger_name).removeHandler(handler)
    handler._listener.stop()
    handler._sink.close()
    handler.close()


def format_tool_name(name, arguments, result=None, window=None, repeated=False):
    """用已有调用参数和分页元数据生成单行操作摘要，不读取证据正文。"""
    parts = [name or "未执行"]
    parts.extend(str(arguments[key]) for key in ("operation", "detector_id", "direction") if arguments.get(key))
    label = "/".join(parts[:3])
    details = []
    page = result.page if result else {}
    if arguments.get("page_token"):
        details.append("续页")
        if page.get("start") is not None and page.get("end") is not None:
            details.append(f"{page['start']}–{page['end']}" + (f"/{page['total']}" if page.get("total") is not None else ""))
        else:
            details.append(str(arguments["page_token"]))
    else:
        if name == "query_detector":
            nodes = arguments.get("node_uuids")
            details.append(f"定向·{len(nodes)}节点" if nodes is not None else "发现")
        if arguments.get("node_uuid"):
            details.append(str(arguments["node_uuid"]).removeprefix("node:")[:8])
        if arguments.get("result_ref"):
            details.append(str(arguments["result_ref"]))
        if arguments.get("relation_types"):
            relations = arguments["relation_types"]
            details.append(str(relations[0]).removeprefix("EVENT_") if len(relations) == 1 else f"{len(relations)}类事件")
        for key in ("case_id", "task_id", "state", "status"):
            if arguments.get(key):
                details.append(str(arguments[key]))
        scope = arguments.get("time")
        if name in {"query_detector", "query_entity_events", "read_audit_events", "compare_normal_profile"}:
            current = scope in (None, "current") or isinstance(scope, dict) and window and scope.get("start") == window.get("window_start") and scope.get("end") == window.get("window_end")
            details.append("当前窗" if current else "指定时间范围")
        if repeated:
            details.append("同参重查")
    if page.get("returned_members") is not None:
        details.append(f"返回{page['returned_members']}项")
    if name == "advance_time" and window:
        details.append("推进窗口")
    return label + ("｜" + "·".join(details) if details else "")


def format_generation_usage(usage):
    """仅展示已测量的输入输出token和思考耗时，不为未知值填零。"""
    parts = []
    if all(isinstance(usage.get(key), (int, float)) for key in ("input_tokens", "output_tokens")):
        parts.append(f"输入/输出token={usage['input_tokens']}/{usage['output_tokens']}")
    if isinstance(usage.get("thinking_seconds"), (int, float)):
        parts.append(f"thinking={usage['thinking_seconds']:.2f}秒")
    return "｜".join(parts)


def relay_vllm_output(path):
    """完整追加服务日志，终端略过周期性吞吐统计。"""
    console = sys.stdout.buffer
    with open(path, "ab", buffering=0) as log:
        for line in sys.stdin.buffer:
            log.write(line)
            if console is not None and not (b"Avg prompt throughput:" in line and b"Avg generation throughput:" in line):
                try:
                    console.write(line)
                except OSError:
                    console = None


if __name__ == "__main__":
    relay_vllm_output(sys.argv[1])
