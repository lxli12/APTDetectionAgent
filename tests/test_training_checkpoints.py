# 回归测试：训练检查点原子发布和中断采样组归档。
import json
import pytest
from storage import atomic_json
from learning.sft import (
    publish_checkpoint,
    verify_checkpoint,
    archive_incomplete_group,
    training_identity,
    bind_output,
)


# 验证恢复指针发布崩溃后仍可恢复完整代际。
def test_atomic_generations_recover_after_pointer_crash(tmp_path):
    identity = {"data": "v1"}

    # 保存配对的测试权重与优化器状态。
    def save(path):
        (path / "weights.bin").write_bytes(b"weights")
        atomic_json(path / "optimizer.json", {"step": 0})

    zero = publish_checkpoint(tmp_path, 0, identity, save)
    old_pointer = (tmp_path / "recovery.json").read_text()

    # 写入不成对权重后模拟优化器保存前崩溃。
    def failure(path):
        (path / "weights.bin").write_bytes(b"unpaired")
        raise RuntimeError("crash before optimizer")

    with pytest.raises(RuntimeError):
        publish_checkpoint(tmp_path, 1, identity, failure)
    assert verify_checkpoint(tmp_path / "recovery.json", identity)[0] == zero
    one = publish_checkpoint(tmp_path, 1, identity, save)
    (tmp_path / "recovery.json").unlink()
    with pytest.raises(ValueError):
        bind_output(tmp_path, identity, resuming=False)
    (tmp_path / "recovery.json").write_text(old_pointer)
    assert verify_checkpoint(tmp_path / "recovery.json", identity)[0] == one
    with pytest.raises(ValueError):
        verify_checkpoint(one, {"data": "v2"})
    (one / "weights.bin").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_checkpoint(one, identity)


# 验证未完成采样组整体归档且输入变化改变身份。
def test_incomplete_group_archived_together_and_input_hash_changes(tmp_path):
    root = tmp_path / "run"
    for name in ("g0", "g2"):
        path = root / "rollouts" / name
        path.mkdir(parents=True)
        (path / "trace").write_text(name)
    archive = archive_incomplete_group(root, ["g0", "g1", "g2", "g3"], "actual-policy")
    assert (archive / "g0" / "trace").read_text() == "g0"
    assert (archive / "g2" / "trace").read_text() == "g2"
    assert not any((root / "rollouts").iterdir())
    data = tmp_path / "data"
    data.write_text("v1")
    config = {"dataset": str(data), "epochs": 2, "resume_from": "ignored"}
    first = training_identity(config, files=("dataset",))
    data.write_text("v2")
    assert training_identity(config, files=("dataset",)) != first
    assert (
        json.loads((archive / "reason.json").read_text())["next_policy_hash"]
        == "actual-policy"
    )
