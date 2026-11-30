from pathlib import Path

import pytest

from alignlab.provenance import (
    adapter_fingerprint,
    canonical_hash,
    create_experiment_manifest,
    hash_file,
    load_experiment_manifest,
    save_experiment_manifest,
    verify_adapter,
    verify_experiment_manifest,
    verify_lineage,
)

BASE_REVISION = "a" * 40
DATASET_HASH = "b" * 64


@pytest.fixture
def adapter_dir(tmp_path):
    path = tmp_path / "adapter"
    path.mkdir()

    (path / "adapter_config.json").write_text(
        '{"r": 16}',
        encoding="utf-8",
    )

    (path / "adapter_model.safetensors").write_bytes(b"synthetic-adapter-weights")

    return path


def make_manifest(
    path: Path,
    method: str = "sft",
    parent_hash: str | None = None,
    revision: str = BASE_REVISION,
):
    manifest = create_experiment_manifest(
        experiment_id=f"test-{method}",
        method=method,
        base_model_id="Qwen/Qwen3-1.7B",
        base_model_revision=revision,
        adapter_dir=path,
        dataset_manifests={"training": DATASET_HASH},
        training_config={
            "learning_rate": 2e-4,
            "lora_rank": 16,
        },
        seed=42,
        parent_adapter_hash=parent_hash,
    )

    save_experiment_manifest(manifest, path)

    return manifest


def test_canonical_hash():
    assert canonical_hash({"a": 1, "b": 2}) == canonical_hash({"b": 2, "a": 1})


def test_file_hash_changes(adapter_dir):
    path = adapter_dir / "adapter_model.safetensors"

    before = hash_file(path)
    path.write_bytes(b"modified")

    assert hash_file(path) != before


def test_adapter_fingerprint(adapter_dir):
    assert len(adapter_fingerprint(adapter_dir)) == 64


def test_manifest_round_trip(adapter_dir):
    manifest = make_manifest(adapter_dir)

    assert load_experiment_manifest(adapter_dir) == manifest


def test_manifest_integrity(adapter_dir):
    manifest = make_manifest(adapter_dir)

    assert verify_experiment_manifest(manifest)

    manifest["seed"] = 123

    assert not verify_experiment_manifest(manifest)


def test_manifest_excluded_from_adapter_hash(adapter_dir):
    before = adapter_fingerprint(adapter_dir)

    make_manifest(adapter_dir)

    assert adapter_fingerprint(adapter_dir) == before


def test_valid_adapter(adapter_dir):
    make_manifest(adapter_dir)

    assert verify_adapter(adapter_dir)["passed"]


def test_modified_adapter(adapter_dir):
    make_manifest(adapter_dir)

    path = adapter_dir / "adapter_model.safetensors"
    path.write_bytes(b"tampered-weights")

    result = verify_adapter(adapter_dir)

    assert not result["passed"]
    assert "adapter_model.safetensors" in result["modified_files"]


def test_unexpected_file(adapter_dir):
    make_manifest(adapter_dir)

    (adapter_dir / "unexpected.txt").write_text(
        "unexpected",
        encoding="utf-8",
    )

    result = verify_adapter(adapter_dir)

    assert not result["passed"]
    assert "unexpected.txt" in result["unexpected_files"]


def test_missing_required_file(adapter_dir):
    (adapter_dir / "adapter_config.json").unlink()

    with pytest.raises(FileNotFoundError):
        adapter_fingerprint(adapter_dir)


def test_unpinned_model_revision(adapter_dir):
    with pytest.raises(ValueError, match="immutable"):
        make_manifest(adapter_dir, revision="main")


def test_dpo_requires_parent(adapter_dir):
    with pytest.raises(ValueError, match="parent"):
        make_manifest(adapter_dir, method="dpo")


def make_child(tmp_path):
    child = tmp_path / "child"
    child.mkdir()

    (child / "adapter_config.json").write_text(
        '{"r": 16}',
        encoding="utf-8",
    )

    (child / "adapter_model.safetensors").write_bytes(b"dpo-weights")

    return child


def test_valid_lineage(adapter_dir, tmp_path):
    parent = make_manifest(adapter_dir)
    child = make_child(tmp_path)

    make_manifest(
        child,
        method="dpo",
        parent_hash=parent["adapter"]["fingerprint"],
    )

    assert verify_lineage(adapter_dir, child)["passed"]


def test_invalid_parent_hash(adapter_dir, tmp_path):
    make_manifest(adapter_dir)
    child = make_child(tmp_path)

    make_manifest(
        child,
        method="dpo",
        parent_hash="c" * 64,
    )

    result = verify_lineage(adapter_dir, child)

    assert not result["passed"]
    assert not result["parent_fingerprint_matches"]


def test_base_model_mismatch(adapter_dir, tmp_path):
    parent = make_manifest(adapter_dir)
    child = make_child(tmp_path)

    make_manifest(
        child,
        method="dpo",
        parent_hash=parent["adapter"]["fingerprint"],
        revision="d" * 40,
    )

    result = verify_lineage(adapter_dir, child)

    assert not result["passed"]
    assert not result["base_model_matches"]


def test_tampered_parent(adapter_dir, tmp_path):
    parent = make_manifest(adapter_dir)
    child = make_child(tmp_path)

    make_manifest(
        child,
        method="dpo",
        parent_hash=parent["adapter"]["fingerprint"],
    )

    (adapter_dir / "adapter_model.safetensors").write_bytes(b"modified-parent")

    result = verify_lineage(adapter_dir, child)

    assert not result["passed"]
    assert not result["parent_integrity"]
