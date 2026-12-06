import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("huggingface_hub")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/publish_verified_adapter.py"

spec = importlib.util.spec_from_file_location(
    "publish_verified_adapter",
    SCRIPT,
)

publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)


def create_adapter(path):
    path.mkdir(parents=True)

    (path / "adapter_config.json").write_text(
        '{"peft_type": "LORA"}',
        encoding="utf-8",
    )

    (path / "adapter_model.safetensors").write_bytes(b"synthetic-weights")

    return path


def test_find_final_adapter(tmp_path):
    adapter = create_adapter(tmp_path / "adapter")

    assert publisher.find_adapter(tmp_path) == adapter


def test_ignore_checkpoints(tmp_path):
    adapter = create_adapter(tmp_path / "adapter")

    create_adapter(tmp_path / "checkpoint-100")

    assert publisher.find_adapter(tmp_path) == adapter


def test_missing_adapter(tmp_path):
    with pytest.raises(RuntimeError, match="found 0"):
        publisher.find_adapter(tmp_path)


def test_multiple_adapters(tmp_path):
    create_adapter(tmp_path / "adapter-one")
    create_adapter(tmp_path / "adapter-two")

    with pytest.raises(RuntimeError, match="found 2"):
        publisher.find_adapter(tmp_path)


def test_incomplete_adapter(tmp_path):
    path = tmp_path / "adapter"
    path.mkdir()

    (path / "adapter_config.json").write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="found 0"):
        publisher.find_adapter(tmp_path)


def test_reject_unverified_legacy_adapter(tmp_path):
    adapter = create_adapter(tmp_path / "adapter")

    with pytest.raises(
        RuntimeError,
        match="Experiment manifest missing",
    ):
        publisher.validate_adapter(adapter, "sft")


def test_ignore_verified_sft_parent(tmp_path):
    adapter = create_adapter(tmp_path / "alignlab-dpo" / "adapter")
    create_adapter(tmp_path / "alignlab-dpo" / "verified_sft_parent")

    assert publisher.find_adapter(tmp_path) == adapter


def test_parent_only_is_not_final_adapter(tmp_path):
    create_adapter(tmp_path / "verified_sft_parent")

    with pytest.raises(RuntimeError, match="found 0"):
        publisher.find_adapter(tmp_path)


def test_parent_does_not_hide_ambiguous_exports(tmp_path):
    create_adapter(tmp_path / "verified_sft_parent")
    create_adapter(tmp_path / "adapter-one")
    create_adapter(tmp_path / "adapter-two")

    with pytest.raises(RuntimeError, match="found 2"):
        publisher.find_adapter(tmp_path)


@pytest.mark.parametrize("recorded", [True, False])
def test_download_hub_metadata(tmp_path, monkeypatch, recorded):
    root = create_adapter(tmp_path / "download")
    attributes = root / ".gitattributes"
    attributes.write_text("*.safetensors filter=lfs\n", encoding="utf-8")
    extra = root / "unexpected.txt"
    extra.write_text("unexpected", encoding="utf-8")
    files = {".gitattributes": "recorded"} if recorded else {}
    monkeypatch.setattr(publisher, "snapshot_download", lambda **kwargs: str(root))
    monkeypatch.setattr(
        publisher, "load_experiment_manifest", lambda path: {"adapter": {"files": files}}
    )

    assert publisher.download_adapter("owner/model", "revision", root, "token") == root
    assert attributes.exists() is recorded
    assert extra.is_file()
    assert (root / "adapter_model.safetensors").read_bytes() == b"synthetic-weights"
