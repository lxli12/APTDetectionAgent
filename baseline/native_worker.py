"""原始完整系统的隔离子进程；不接收评价标签或评价文件路径。"""

import argparse
import datetime
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import site
import time
import traceback

from baseline.native_runtime import (
    NativeRun,
    offline_nltk,
    seed_runtime,
    trusted_native_load,
)
from storage import atomic_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a pinned native baseline backend")
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args(argv)
    job = json.loads(args.job.read_text())
    if os.environ.get("PYTHONHASHSEED") != str(job["seed"]):
        raise ValueError("Native baseline requires PYTHONHASHSEED matching --seed")
    extra = os.environ.get("BASELINE_EXTRA")
    if extra:
        site.addsitedir(extra)
    # bare config 名称属于部分上游；先固定项目输入类的模块绑定。
    importlib.import_module("env.schemas")
    importlib.import_module("preprocessing.datasets")
    import torch
    import wandb

    context = NativeRun(
        job["system"],
        job["dataset"],
        job["seed"],
        Path(job["store"]),
        Path(job["output"]),
        Path(job["source_root"]),
        job["configuration"],
        job["device"],
        job["cpu_threads"],
        job["stage"],
        job.get("pipeline", "baseline"),
    )
    seed_runtime(context.seed, context.cpu_threads)
    if context.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for native baseline but unavailable")
    trusted_native_load(context.output)
    offline_nltk()
    from threadpoolctl import threadpool_info, threadpool_limits

    pools = threadpool_limits(limits=context.cpu_threads)
    wandb.init(mode="disabled", project="apt-full-baselines")
    started = time.perf_counter()
    versions = {}
    for name in (
        "torch",
        "torch-geometric",
        "numpy",
        "scipy",
        "gensim",
        "pandas",
        "scikit-learn",
        "yacs",
        "NearPy",
        "nostril",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    metadata = {
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pid": os.getpid(),
        "platform": platform.platform(),
        "packages": versions,
        "seed": context.seed,
        "pythonhashseed": os.environ["PYTHONHASHSEED"],
        "cpu_threads": torch.get_num_threads(),
        "device": context.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "blas_coretype": os.environ.get("OPENBLAS_CORETYPE"),
        "ground_truth_supplied": False,
        "native_thread_pools": threadpool_info(),
    }
    atomic_json(context.output / "native-runtime.json", metadata, indent=2)
    try:
        backend = importlib.import_module("baseline.backends." + context.system)
        backend.run(context)
        required = (
            "scores/calibration.json"
            if context.stage == "prepare"
            else "scores/nodes.csv"
        )
        if not (context.output / required).is_file():
            raise ValueError("Native backend returned without published predictions")
        atomic_json(
            context.output / "native-status.json",
            {"status": "complete", "seed": context.seed},
            indent=2,
        )
    except Exception as error:
        (context.output / "native-error.log").write_text(traceback.format_exc())
        atomic_json(
            context.output / "native-status.json",
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "message": str(error),
            },
            indent=2,
        )
        raise
    finally:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        metadata.update(
            {
                "wall_seconds": time.perf_counter() - started,
                "max_rss_bytes": int(
                    rss if platform.system() == "Darwin" else rss * 1024
                ),
            }
        )
        atomic_json(context.output / "native-runtime.json", metadata, indent=2)
        wandb.finish()
        pools.restore_original_limits()


if __name__ == "__main__":
    main()
