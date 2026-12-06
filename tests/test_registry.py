import pytest

from openmanus.config import STORAGE
from openmanus.models import get, table


def test_registry_contains_all_requested_models():
    names = {get(n).name for n in [
        "qwen-3.8-27b-uncensored",
        "glm-5.3-flash-uncensored-gguf",
        "glm-5.3-uncensored-fp8",
        "huihui-glm-5.3-abliterated-gguf",
        "huihui-glm-5.3-flash-abliterated-gguf",
        "glm-4.7-flash-heretic",
        "deepseek-v4.1-flash-1017-uncensored",
        "deepseek-v4.1-flash-uncensored-fp8",
        "qwen3-space-agent-claude-4b-gguf",
        "abliteration-large-flash",
    ]}
    assert len(names) == 10


def test_get_unknown_model_raises():
    with pytest.raises(KeyError):
        get("does-not-exist")


def test_table_lists_models_and_disk():
    out = table()
    assert "huihui-glm-5.3-abliterated-gguf" in out
    assert "junafinity/Qwen-3.8-27B-Uncensored" in out
    assert STORAGE.free_gb() > 0


def test_storage_budget_enforced(tmp_path, monkeypatch):
    from openmanus.config import StorageConfig

    cfg = StorageConfig(root=tmp_path, min_free_gb=1_000_000)
    with pytest.raises(RuntimeError, match="policy requires"):
        cfg.ensure_budget(needed_gb=1)


def test_no_secrets_in_source():
    import pathlib

    pkg = pathlib.Path(__file__).parent.parent / "openmanus"
    for path in pkg.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "hf_APG" not in text, f"hardcoded HF token in {path}"
        assert "ak_ITqm" not in text, f"hardcoded API key in {path}"
