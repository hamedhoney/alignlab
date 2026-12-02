import sys
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))

from validate_frozen_submission import (  # noqa: E402
    REQUIRED_FILES,
    require_equal,
    sha256_file,
    validate_authorization,
    validate_files,
    validate_metadata,
    validate_parent_manifests,
)


@pytest.fixture
def experiment():
    return {
        "kernel_id": "hamedhani/alignlab-dpo-sft-pilot-baseline",
        "parent": {
            "kaggle_dataset": "hamedhani/alignlab-sft-pilot-adapter",
        },
    }


@pytest.fixture
def metadata(experiment):
    return {
        "id": experiment["kernel_id"],
        "code_file": "03_dpo_frozen_experiment.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [
            experiment["parent"]["kaggle_dataset"],
        ],
        "competition_sources": [],
        "kernel_sources": [],
    }


def test_authorization():
    validate_authorization(True)


@pytest.mark.parametrize("value", [False, None, 0, "true"])
def test_missing_authorization(value):
    with pytest.raises(ValueError, match="not authorized"):
        validate_authorization(value)


def test_equal_values():
    require_equal("expected", "expected", "test")


def test_mismatched_values():
    with pytest.raises(ValueError, match="Verification mismatch"):
        require_equal("wrong", "expected", "test")


def test_valid_metadata(metadata, experiment):
    validate_metadata(metadata, experiment)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", "example/wrong"),
        ("code_file", "wrong.ipynb"),
        ("language", "r"),
        ("kernel_type", "script"),
        ("is_private", False),
        ("enable_gpu", False),
        ("enable_internet", False),
        ("dataset_sources", ["example/wrong"]),
        ("competition_sources", ["unexpected"]),
        ("kernel_sources", ["unexpected"]),
    ],
)
def test_invalid_metadata(metadata, experiment, field, value):
    changed = deepcopy(metadata)
    changed[field] = value

    with pytest.raises(ValueError):
        validate_metadata(changed, experiment)


def test_required_files(tmp_path):
    for name in REQUIRED_FILES:
        (tmp_path / name).write_text(
            "{}",
            encoding="utf-8",
        )

    validate_files(tmp_path)


def test_missing_file(tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        validate_files(tmp_path)


def test_symlink_rejected(tmp_path):
    target = tmp_path / "target.json"
    target.write_text("{}", encoding="utf-8")

    for name in REQUIRED_FILES:
        (tmp_path / name).symlink_to(target)

    with pytest.raises(ValueError, match="unsafe"):
        validate_files(tmp_path)


def test_file_fingerprint(tmp_path):
    path = tmp_path / "artifact.json"

    path.write_text("original", encoding="utf-8")
    original = sha256_file(path)

    path.write_text("modified", encoding="utf-8")
    modified = sha256_file(path)

    assert len(original) == 64
    assert original != modified


def test_parent_manifest_authentication():
    frozen = {
        "parent_training_manifest.json": "a" * 64,
        "parent_validation_manifest.json": "b" * 64,
    }

    parent = {
        "manifests/training.json": "a" * 64,
        "manifests/validation.json": "b" * 64,
    }

    validate_parent_manifests(frozen, parent)


def test_parent_manifest_tampering():
    frozen = {
        "parent_training_manifest.json": "c" * 64,
        "parent_validation_manifest.json": "b" * 64,
    }

    parent = {
        "manifests/training.json": "a" * 64,
        "manifests/validation.json": "b" * 64,
    }

    with pytest.raises(ValueError, match="manifest"):
        validate_parent_manifests(frozen, parent)
