# 检查历史模型类路径与当前实现的读取兼容性。
import sys
import types
import pytest

torch = pytest.importorskip("torch")
from storage import load_tensor_artifact
from preprocessing.graphs import CollatableTemporalData


def test_existing_graph_cache_loads_without_old_module(tmp_path, monkeypatch):
    names = [
        "apt_agent.detectors.components",
        "apt_agent.detectors.components.utils",
        "apt_agent.detectors.components.utils.data_utils",
    ]
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    old = type(
        "CollatableTemporalData", (CollatableTemporalData,), {"__module__": names[-1]}
    )
    sys.modules[names[-1]].CollatableTemporalData = old
    data = old(
        src=torch.tensor([1, 2]), dst=torch.tensor([3, 4]), t=torch.tensor([5, 6])
    )
    path = tmp_path / "historical.pt"
    torch.save(data, path)
    before = path.read_bytes()
    for name in names:
        monkeypatch.delitem(sys.modules, name)
    restored = load_tensor_artifact(path, weights_only=False)
    assert type(restored) is CollatableTemporalData
    assert torch.equal(restored.src, data.src)
    assert torch.equal(restored.dst, data.dst)
    assert torch.equal(restored.t, data.t)
    assert path.read_bytes() == before
    assert all(name not in sys.modules for name in names)
