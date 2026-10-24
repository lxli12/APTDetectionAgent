#!/usr/bin/env python3
# TEMP-EXPERIMENT: 正式实验前删除或移出主实现；现有中断续跑保留（development/release-cleanup.txt）。
"""Synthetic encoding/storage benchmark; never an experiment or inference score.

Run locally: PYTHONPATH=src python ops/benchmark_checkpoint_storage.py --mib 16
Compares the previous Base64/JSON/gzip component encoding with binary blocks.
Both formats must restore the same bytes; timings include file fsync.
The new block format also syncs directory entries.
"""

import argparse
import base64
import gzip
import json
import os
from pathlib import Path
import random
import tempfile
import time

from env.checkpoint_store import BinaryState, BlockStore
from storage import digest


def benchmark(mib):
    if not 1 <= mib <= 256:
        raise ValueError("benchmark fixture must be between 1 and 256 MiB")
    rng = random.Random(42)
    initial = rng.randbytes(mib * 1024 * 1024)
    delta = rng.randbytes(64 * 1024)
    with tempfile.TemporaryDirectory(prefix="apt-checkpoint-bench-") as directory:
        root = Path(directory)
        legacy = []
        for index, raw in enumerate((initial, initial + delta)):
            began = time.perf_counter()
            state = {"state": base64.b64encode(raw).decode()}
            identity = digest(state)
            path = root / f"legacy-{index}.json.gz"
            with gzip.open(path, "wt", compresslevel=1) as f:
                json.dump(state, f, sort_keys=True, separators=(",", ":"))
            with path.open("rb") as f:
                os.fsync(f.fileno())
            seconds = time.perf_counter() - began
            with gzip.open(path, "rt") as f:
                restored = json.load(f)
            assert digest(restored) == identity
            assert base64.b64decode(restored["state"]) == raw
            legacy.append({"seconds": seconds, "written_bytes": path.stat().st_size})
        store = BlockStore(root / "blocks")
        chunks = [BinaryState(initial)]
        incremental = []
        for index in range(2):
            if index:
                chunks.append(BinaryState(delta))
            began = time.perf_counter()
            ref, stats = store.save({"history": chunks})
            seconds = time.perf_counter() - began
            restored = store.load(ref)
            assert b"".join(x.data for x in restored["history"]) == (
                initial if not index else initial + delta
            )
            incremental.append({"seconds": seconds, **stats})
    return {
        "kind": "synthetic encoding/storage benchmark, not a CADETS experiment",
        "initial_binary_bytes": len(initial),
        "next_window_added_bytes": len(delta),
        "same_restored_bytes": True,
        "legacy": legacy,
        "incremental": incremental,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(benchmark(args.mib), indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)
