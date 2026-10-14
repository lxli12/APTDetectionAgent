"""API 密钥读取优先级及权限边界，不发出网络请求。"""

import json

import pytest

from baseline.services import api_key


def test_environment_overrides_credentials_file(monkeypatch):
    monkeypatch.setenv("TEST_BASELINE_KEY", "environment-value")
    assert (
        api_key({"api_key_env": "TEST_BASELINE_KEY", "credentials_file": "/missing"})
        == "environment-value"
    )


def test_private_credentials_file(tmp_path, monkeypatch):
    monkeypatch.delenv("TEST_BASELINE_KEY", raising=False)
    path = tmp_path / "credentials.json"
    path.write_text(json.dumps({"TEST_BASELINE_KEY": "fixture-only"}))
    path.chmod(0o600)
    config = {"api_key_env": "TEST_BASELINE_KEY", "credentials_file": str(path)}
    assert api_key(config) == "fixture-only"
    path.chmod(0o644)
    with pytest.raises(PermissionError):
        api_key(config)


def test_missing_credentials_is_explicit(monkeypatch):
    monkeypatch.delenv("TEST_BASELINE_KEY", raising=False)
    with pytest.raises(ValueError, match="TEST_BASELINE_KEY"):
        api_key({"api_key_env": "TEST_BASELINE_KEY"})
