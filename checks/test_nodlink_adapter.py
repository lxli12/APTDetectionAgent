"""只验证观察到的属性投影与原始训练边界，不伪造原始模型结果。"""

# 模块关系：夹具与模拟输入 → 调用真实实现 → 核验状态、边界和返回合同；通过检查不代表真实攻击检测效果。

import ast
from pathlib import Path

from baseline.nodlink_io import project_event, training_prefix


# 用途：构造含明确属性的合成实体，不从标识猜测缺失字段。
# 输入：id_：本测试参数化提供的 id_ 场景值，具体取值见对应装饰器或调用点。
#       type_：本测试参数化提供的 type_ 场景值，具体取值见对应装饰器或调用点。
#       attributes：实体属性映射或模型属性名集合。
# 返回：字典（id, type, attributes）。
def node(id_, type_, **attributes):
    return {"id": id_, "type": type_, "attributes": attributes}


# 用途：验证原生读操作方向使用已观察的进程／文件属性。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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


# 用途：验证缺失父进程和不支持操作产生明确覆盖缺口。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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


# 用途：验证 clone 使用双方真实命令，网络属性不编造缺失端口。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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


# 用途：验证训练前缀保留原始校准且不混入测试分析。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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
