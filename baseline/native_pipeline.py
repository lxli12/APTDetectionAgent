"""公开完整系统入口：固定输入 → 原生模型子进程 → 独立评价。"""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

from baseline.common import baseline_root, prepare_shared_store
from baseline.native_io import verify_upstream
from storage import atomic_json, file_hash


def python_command(module):
    flags = ["-S"] if sys.flags.no_site else []
    return [sys.executable, *flags, "-m", module]


def run(args, config):
    if args.protocol != "normal_validation":
        raise ValueError("Native source adapters require normal_validation")
    if args.stage != "all":
        raise ValueError(
            "Native full systems currently run all stages; select --stage all"
        )
    root = baseline_root(args, config)
    out = root / f"seed-{args.seed}" / args.protocol
    out.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent / config.get(
        "source_directory", args.system
    )
    identity = verify_upstream(source, config["source_revision"])
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = prepare_shared_store(args.source_run, args.dataset, root.parent)
        snapshot = {
            "dataset": args.dataset,
            "system": args.system,
            "seed": args.seed,
            "protocol": args.protocol,
            "stage": args.stage,
            "configuration": config,
            "source": identity,
            "public_input": json.loads((store.parent / "source.json").read_text()),
            "device": args.device or config.get("device", "cuda"),
            "cpu_threads": args.cpu_threads or config.get("cpu_threads", 8),
            "integration_hashes": {
                str(p.relative_to(Path(__file__).parent)): file_hash(p)
                for p in [
                    Path(__file__),
                    Path(__file__).with_name("native_worker.py"),
                    Path(__file__).with_name("native_runtime.py"),
                    Path(__file__).with_name("native_io.py"),
                    Path(__file__).with_name("common.py"),
                    Path(__file__).with_name("evaluation.py"),
                    *(
                        [Path(__file__).with_name("nodlink_io.py")]
                        if args.system == "nodlink"
                        else []
                    ),
                    Path(__file__).parent / "backends" / f"{args.system}.py",
                    *(
                        [Path(__file__).parent / "backends/pidsmaker.py"]
                        if args.system in {"orthrus", "velox"}
                        else []
                    ),
                ]
            },
        }
        saved = out / "configuration.yaml"
        if saved.exists() and yaml.safe_load(saved.read_text()) != snapshot:
            raise ValueError(
                "Existing baseline has different frozen inputs or code; choose a new output root"
            )
        saved.write_text(yaml.safe_dump(snapshot, sort_keys=False))
        status = out / "status.json"
        if (
            status.exists()
            and json.loads(status.read_text()).get("status") == "complete"
        ):
            from baseline.native_runtime import check_frozen_checkpoint

            check_frozen_checkpoint(out)
            metrics = json.loads((out / "evaluation/metrics.json").read_text())
            if metrics["prediction_hash"] != file_hash(out / "scores/nodes.csv"):
                raise ValueError(
                    "Completed baseline predictions changed after evaluation"
                )
            return
        job = out / "native-job.json"
        atomic_json(
            job,
            {
                **snapshot,
                "store": str(store.resolve()),
                "output": str(out.resolve()),
                "source_root": str(source),
            },
            indent=2,
        )
        environment = dict(
            os.environ,
            PYTHONHASHSEED=str(args.seed),
            WANDB_MODE="disabled",
            OMP_NUM_THREADS=str(snapshot["cpu_threads"]),
        )
        if config.get("blas_coretype"):
            environment["OPENBLAS_CORETYPE"] = config["blas_coretype"]
        started = time.perf_counter()
        try:
            atomic_json(
                status, {"status": "native_model_running", "seed": args.seed}, indent=2
            )
            subprocess.run(
                [*python_command("baseline.native_worker"), "--job", str(job)],
                env=environment,
                check=True,
            )
            atomic_json(
                status,
                {"status": "independent_evaluation", "seed": args.seed},
                indent=2,
            )
            subprocess.run(
                [
                    *python_command("baseline.evaluation"),
                    "--data-root",
                    str(args.data_root),
                    "--dataset",
                    args.dataset,
                    "--output",
                    str(out),
                    "--store",
                    str(store),
                ],
                env=environment,
                check=True,
            )
            atomic_json(
                status,
                {
                    "status": "complete",
                    "seed": args.seed,
                    "protocol": args.protocol,
                    "source_revision": identity["revision"],
                    "wall_seconds": time.perf_counter() - started,
                    "test_metrics_used_for_selection": False,
                },
                indent=2,
            )
        except Exception as error:
            atomic_json(
                status,
                {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "message": str(error),
                    "seed": args.seed,
                },
                indent=2,
            )
            raise
