"""TEMP-EXPERIMENT: release only the audited CADETS diagnostic stop at 839.

Run offline after all roles exit. Keep the stopped checkpoint and worker manifest;
publish a new content-addressed manifest with identical replay/detector tickets.
"""

import argparse
import copy
import json
import os
from pathlib import Path

from storage import atomic_json, digest

SOURCE_HASH = "sha256:9e0ce3815908f28d8b23e9576c5e568021a3fb0604c1db4dac5559608b675e48"
WORKER_HASH = "sha256:9abbf44c48066d789b7ad39bc86a71b81de438af20f990f2aedb88404eb4756a"


def release_stop(checkpoint, worker):
    if digest(checkpoint) != SOURCE_HASH or digest(worker) != WORKER_HASH:
        raise ValueError("not the reviewed complete checkpoint/worker pair")
    env = checkpoint["environment"]
    counters = env["counters"]
    if (
        checkpoint["trace_sequence"] != 839
        or env["worker_state_ref"] != WORKER_HASH
        or worker["format"] != "shared_worker_state_v3"
        or worker["state"]["counters"] != counters
        or worker["state"]["task"] != env["task"]
        or env["task"]["run_id"] != "cadets-qwen3-8b-cont-20261027"
        or counters["done"] is not True
        or counters["reason"] != "validation_window_limit"
        or counters["manifest"]["release_sequence"] != 239
        or counters["manifest"]["window_end"] != 1523547900000000000
        or checkpoint["visible_until_exclusive"] != 1523547900000000000
        or counters["manifest"]["window_end"] >= env["task"]["end_ns"]
        or any(counters["exhaustion"].values())
    ):
        raise ValueError("diagnostic continuation boundary mismatch")
    # Copy only changed containers; all evidence and component tickets retain values.
    active = dict(counters, done=False, reason=None)
    new_worker = dict(worker, state=dict(worker["state"], counters=active))
    new_checkpoint = dict(
        checkpoint,
        environment=dict(env, counters=active, worker_state_ref=digest(new_worker)),
    )
    return new_checkpoint, new_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    path = args.output / "state/checkpoint.json"
    if any((path.parent / "checkpoint-journal").iterdir()):
        raise ValueError("pending checkpoint journal")
    checkpoint = json.loads(path.read_text())
    source = args.worker_root / (WORKER_HASH[7:] + ".json")
    worker = json.loads(source.read_text())
    candidate, new_worker = release_stop(checkpoint, worker)
    # Reversing the two stop fields and reference must reproduce the source exactly.
    restored = copy.deepcopy(candidate)
    restored["environment"] = checkpoint["environment"]
    if restored != checkpoint:
        raise AssertionError("unrelated checkpoint changes")
    args.archive.mkdir(parents=True, exist_ok=False)
    (args.archive / "checkpoint-stopped.json").write_bytes(path.read_bytes())
    receipt = {
        "source_checkpoint": SOURCE_HASH,
        "source_worker": WORKER_HASH,
        "target_checkpoint": digest(candidate),
        "target_worker": digest(new_worker),
        "trace_sequence": 839,
        "window": 239,
        "changed_fields": [
            "environment.counters.done",
            "environment.counters.reason",
            "environment.worker_state_ref",
            "worker.state.counters.done",
            "worker.state.counters.reason",
        ],
        "component_ticket_unchanged": worker["ticket"] == new_worker["ticket"],
        "authorization": "Human requested full Agent continuation after diagnostic 239",
    }
    atomic_json(args.archive / "migration.json", receipt)
    destination = args.worker_root / (digest(new_worker)[7:] + ".json")
    if destination.exists():
        if json.loads(destination.read_text()) != new_worker:
            raise ValueError("existing target worker differs")
    else:
        atomic_json(destination, new_worker, indent=None)
        os.chown(destination, source.stat().st_uid, source.stat().st_gid)
        os.chmod(destination, source.stat().st_mode & 0o777)
    owner = path.stat()
    atomic_json(path, candidate)
    os.chown(path, owner.st_uid, owner.st_gid)
    os.chmod(path, owner.st_mode & 0o777)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
