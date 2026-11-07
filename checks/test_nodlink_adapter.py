"""只验证观察到的属性投影与原始训练边界，不伪造原始模型结果。"""

import ast
from pathlib import Path

from baseline.nodlink_io import project_event, training_prefix


def node(id_, type_, **attributes):
    return {"id": id_, "type": type_, "attributes": attributes}


def test_read_direction_uses_real_process_and_file_attributes():
    process = node(1, "subject", cmd="/actual/program --flag", path="/actual/program")
    file = node(2, "file", path="/actual/input")
    value, reason = project_event(file, process, "EVENT_READ")
    assert reason is None
    key, row, aliases = value
    assert key == "FILE"
    assert row == {
        "evt.type": "read",
        "proc.cmdline": "/actual/program --flag",
        "proc.pcmdline": None,
        "fd.name": "/actual/input",
    }
    assert aliases == ((1, "/actual/program --flag"), (2, "/actual/input"))


def test_missing_parent_and_unsupported_operations_are_explicit_gaps():
    process = node(1, "subject", cmd="observed command")
    file = node(2, "file", path="/observed/executable")
    assert project_event(process, file, "EVENT_EXECUTE") == (
        None,
        "missing_parent_or_child_process",
    )
    assert project_event(process, file, "EVENT_OPEN") == (
        None,
        "unsupported_native_operation",
    )
    assert project_event(process, node(3, "file"), "EVENT_READ") == (
        None,
        "missing_observed_attributes",
    )


def test_clone_uses_both_observed_commands_and_netflow_never_invents_port():
    parent = node(1, "subject", path="/actual/parent")
    child = node(2, "subject", cmd="actual child")
    value, reason = project_event(parent, child, "EVENT_CLONE")
    assert reason is None
    assert value[1]["proc.pcmdline"] == "/actual/parent"
    assert value[1]["proc.cmdline"] == "actual child"
    network = node(
        3, "netflow", src_addr="192.0.2.1", dst_addr="198.51.100.2", dst_port=443
    )
    value, reason = project_event(parent, network, "EVENT_SENDMSG")
    assert reason is None
    assert value[1]["fd.name"] == "192.0.2.1->198.51.100.2:443"


def test_training_prefix_retains_original_calibration_and_omits_test_analysis():
    path = Path(__file__).resolve().parents[1] / "baseline/nodlink/src/Sysdig/train.py"
    tree = training_prefix(path.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.If))
    text = ast.unparse(main)
    assert "np.percentile(loss_dist, 80)" in text
    assert "torch.optim.Adam" in text
    assert "model.encoder.kl" in text
    assert "process-event-anomaly.txt" not in text
    assert "attack_process" not in text
    assert "test_data =" not in text
