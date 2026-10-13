# 回归测试：数据库快照切换时的官方日期约束。
from config import build_config
from preprocessing.datasets import public_dataset
import pytest


# 验证更换快照数据库不改变官方日期范围。
def test_snapshot_database_does_not_change_official_dates(tmp_path):
    config = build_config(
        "velox",
        "CLEARSCOPE_E3",
        tmp_path,
        {"database": "apt_snapshot_fixture"},
        use_cpu=True,
    )
    assert config.dataset.database == "apt_snapshot_fixture"
    assert config.dataset.database_all_file == "apt_snapshot_fixture"
    source = public_dataset("CLEARSCOPE_E3")
    assert config.dataset.name == "CLEARSCOPE_E3"
    for field in ("train_dates", "val_dates", "test_dates"):
        assert config.dataset[field] == source[field]
    assert public_dataset("CLEARSCOPE_E3")["database"] == "clearscope_e3"
    with pytest.raises(ValueError):
        build_config("velox", "CLEARSCOPE_E3", tmp_path, {"databse": "typo"})
