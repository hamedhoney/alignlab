import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))

from distribute_verified_sft import (  # noqa: E402
    file_inventory,
    load_config,
    verify_expected,
)


def make_config():
    return {
        "schema_version": 1,
        "method": "sft",
        "repository": "example/sft",
        "revision": "a" * 40,
        "experiment_id": "sft-test",
        "adapter_fingerprint": "b" * 64,
        "manifest_fingerprint": "c" * 64,
        "base_model": {
            "id": "Qwen/Qwen3-1.7B",
            "revision": "d" * 40,
        },
        "kaggle_dataset": "example/adapter",
        "training_examples": 100,
        "validation_examples": 20,
    }


def make_report(config):
    return {
        "passed": True,
        "experiment_id": config["experiment_id"],
        "adapter_fingerprint": config["adapter_fingerprint"],
        "manifest_fingerprint": config["manifest_fingerprint"],
        "base_model": config["base_model"],
        "datasets": {
            "training": {"num_examples": 100},
            "validation": {"num_examples": 20},
        },
    }


def test_load_config(tmp_path):
    path = tmp_path / "config.json"
    config = make_config()

    path.write_text(json.dumps(config), encoding="utf-8")

    assert load_config(path) == config


def test_mutable_revision_rejected(tmp_path):
    path = tmp_path / "config.json"
    config = make_config()
    config["revision"] = "main"

    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="immutable"):
        load_config(path)


def test_invalid_fingerprint_rejected(tmp_path):
    path = tmp_path / "config.json"
    config = make_config()
    config["adapter_fingerprint"] = "invalid"

    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="fingerprint"):
        load_config(path)


def test_expected_artifact():
    config = make_config()

    verify_expected(make_report(config), config)


def test_changed_adapter_rejected():
    config = make_config()
    report = make_report(config)
    report["adapter_fingerprint"] = "e" * 64

    with pytest.raises(RuntimeError, match="mismatch"):
        verify_expected(report, config)


def test_changed_training_count_rejected():
    config = make_config()
    report = make_report(config)

    report["datasets"]["training"]["num_examples"] = 99

    with pytest.raises(RuntimeError, match="Training example"):
        verify_expected(report, config)


def test_failed_verification_rejected():
    config = make_config()
    report = make_report(config)
    report["passed"] = False

    with pytest.raises(RuntimeError, match="verification failed"):
        verify_expected(report, config)


def test_file_inventory(tmp_path):
    (tmp_path / "adapter_config.json").write_text(
        "{}",
        encoding="utf-8",
    )

    (tmp_path / "adapter_model.safetensors").write_bytes(b"synthetic-weights")

    manifests = tmp_path / "manifests"
    manifests.mkdir()

    (manifests / "training.json").write_text(
        "{}",
        encoding="utf-8",
    )

    inventory = file_inventory(tmp_path)

    assert len(inventory) == 3
    assert "manifests/training.json" in inventory
    assert all(len(value) == 64 for value in inventory.values())


def test_inventory_detects_modified_file(tmp_path):
    path = tmp_path / "weights.bin"

    path.write_bytes(b"original")
    original = file_inventory(tmp_path)

    path.write_bytes(b"modified")
    modified = file_inventory(tmp_path)

    assert original != modified


def test_inventory_ignores_kaggle_metadata(tmp_path):
    (tmp_path / "weights.bin").write_bytes(b"weights")

    original = file_inventory(tmp_path)

    (tmp_path / "dataset-metadata.json").write_text(
        "{}",
        encoding="utf-8",
    )

    assert file_inventory(tmp_path) == original


def test_empty_inventory_rejected(tmp_path):
    with pytest.raises(RuntimeError, match="empty"):
        file_inventory(tmp_path)
