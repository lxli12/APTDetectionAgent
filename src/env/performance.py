"""Private wall-clock telemetry; never a model observation or timing claim."""

import json
import os
import time
import logging
from functools import wraps
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

_lock = Lock()


@contextmanager
def measured(stage, **metadata):
    start = time.perf_counter()
    try:
        yield
    finally:
        destination = os.environ.get("APT_RUNTIME_TIMINGS")
        if destination:
            row = {
                "stage": stage,
                "seconds": time.perf_counter() - start,
                "unix_time": time.time(),
                **metadata,
            }
            try:
                with _lock:
                    with Path(destination).open("a") as stream:
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
            except OSError:
                logging.getLogger(__name__).exception("Runtime timing output failed")


def timed(stage):
    def decorate(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            with measured(stage):
                return function(*args, **kwargs)

        return wrapper

    return decorate
