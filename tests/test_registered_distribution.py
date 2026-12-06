import sys
from copy import deepcopy
from pathlib import Path

import pytest

from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))

from distribute_registered_adapter import (  # noqa: E402
    export_adapter_config,
    register_distribution,
    validate_distribution,
    validate_model_id,
)


@pytest.fixture
def registry():
    return ModelRegistry.load(ROOT / "configs/model-registry.json")


@pytest.fixture
def config(registry):
    return registry.export_sft_config("sft-pilot")


@pytest.fixture
def report(config):
    verification = {
        "experiment_id": config["experiment_id"],
        "method": "sft",
        "base_model": config["base_model"],
        "adapter_fingerprint": config["adapter_fingerprint"],
        "manifest_fingerprint": config["manifest_fingerprint"],
        "datasets": {
            "training": {
                "num_examples": config["training_examples"],
            },
            "validation": {
                "num_examples": config["validation_examples"],
            },
        },
        "passed": True,
    }

    return {
        "schema_version": 1,
        "model_id": "sft-pilot",
        "source_repository": config["repository"],
        "source_revision": config["revision"],
        "destination_dataset": config["kaggle_dataset"],
        "source_verification": deepcopy(verification),
        "destination_verification": deepcopy(verification),
        "file_inventory": {
            "adapter_model.safetensors": "a" * 64,
        },
        "file_count": 1,
        "published": True,
        "dry_run": False,
        "passed": True,
        "kaggle_dataset_version": 1,
    }


@pytest.mark.parametrize(
    "model_id",
    [
        "sft-smoke",
        "sft-pilot",
        "sft-research",
    ],
)
def test_valid_model_id(model_id):
    validate_model_id(model_id)


@pytest.mark.parametrize(
    "model_id",
    [
        "../unsafe",
        "sft/pilot",
        "",
        "SFT-PILOT",
    ],
)
def test_invalid_model_id(model_id):
    with pytest.raises(ValueError, match="identifier"):
        validate_model_id(model_id)


def test_valid_distribution(report, config):
    validate_distribution(report, config)


def test_failed_distribution(report, config):
    report["passed"] = False

    with pytest.raises(ValueError, match="verification failed"):
        validate_distribution(report, config)


def test_unpublished_distribution(report, config):
    report["published"] = False

    with pytest.raises(ValueError, match="not published"):
        validate_distribution(report, config)


def test_dry_run_rejected(report, config):
    report["dry_run"] = True

    with pytest.raises(ValueError, match="dry run"):
        validate_distribution(report, config)


def test_wrong_repository(report, config):
    report["source_repository"] = "example/wrong"

    with pytest.raises(ValueError, match="repository mismatch"):
        validate_distribution(report, config)


def test_wrong_revision(report, config):
    report["source_revision"] = "b" * 40

    with pytest.raises(ValueError, match="revision mismatch"):
        validate_distribution(report, config)


def test_wrong_destination(report, config):
    report["destination_dataset"] = "example/wrong"

    with pytest.raises(ValueError, match="dataset mismatch"):
        validate_distribution(report, config)


def test_source_destination_mismatch(report, config):
    report["destination_verification"]["adapter_fingerprint"] = "c" * 64

    with pytest.raises(ValueError, match="verification differ"):
        validate_distribution(report, config)


def test_wrong_adapter_identity(report, config):
    for key in (
        "source_verification",
        "destination_verification",
    ):
        report[key]["adapter_fingerprint"] = "c" * 64

    with pytest.raises(ValueError, match="identity mismatch"):
        validate_distribution(report, config)


def test_wrong_training_size(report, config):
    for key in (
        "source_verification",
        "destination_verification",
    ):
        report[key]["datasets"]["training"]["num_examples"] = 100

    with pytest.raises(ValueError, match="Dataset size mismatch"):
        validate_distribution(report, config)


def test_invalid_inventory_count(report, config):
    report["file_count"] = 15

    with pytest.raises(ValueError, match="inventory"):
        validate_distribution(report, config)


def test_invalid_file_hash(report, config):
    report["file_inventory"]["adapter_model.safetensors"] = "bad"

    with pytest.raises(ValueError, match="fingerprint"):
        validate_distribution(report, config)


def test_register_distribution(registry, report):
    original = registry.get("sft-pilot")

    updated = register_distribution(
        registry,
        "sft-pilot",
        report,
        "results/pilot/distribution_report.json",
    )

    model = updated.get("sft-pilot")

    assert model["distribution_verified"] is True
    assert model["kaggle_dataset_version"] == 1
    assert model["adapter_fingerprint"] == original["adapter_fingerprint"]
    assert model["revision"] == original["revision"]


def test_original_registry_unchanged(registry, report):
    original = deepcopy(registry.payload)

    register_distribution(
        registry,
        "sft-pilot",
        report,
        "results/pilot/distribution_report.json",
    )

    assert registry.payload == original


def test_other_models_unchanged(registry, report):
    updated = register_distribution(
        registry,
        "sft-pilot",
        report,
        "results/pilot/distribution_report.json",
    )

    assert updated.get("sft-smoke") == registry.get("sft-smoke")
    assert updated.get("dpo-smoke") == registry.get("dpo-smoke")


def test_invalid_dataset_version(registry, report):
    report["kaggle_dataset_version"] = 0

    with pytest.raises(ValueError, match="dataset version"):
        register_distribution(
            registry,
            "sft-pilot",
            report,
            "results/pilot/distribution_report.json",
        )


def test_unknown_dataset_version(registry, report):
    report["kaggle_dataset_version"] = None

    updated = register_distribution(
        registry,
        "sft-pilot",
        report,
        "results/pilot/distribution_report.json",
    )

    model = updated.get("sft-pilot")

    assert model["distribution_verified"] is True
    assert model.get("kaggle_dataset_version") is None


def test_unverified_model_rejected(registry):
    payload = deepcopy(registry.payload)

    for model_id in list(payload["models"]):
        if payload["models"][model_id].get("parent") == "sft-research":
            del payload["models"][model_id]

    payload["models"]["sft-research"]["status"] = "training"
    payload["models"]["sft-research"]["distribution_verified"] = False

    pending = ModelRegistry(payload)

    with pytest.raises(ValueError, match="not verified"):
        pending.export_sft_config("sft-research")


@pytest.mark.parametrize("seed", [42, 123, 456])
def test_dpo_distribution(registry, report, seed):
    model_id = f"dpo-research-seed-{seed}"
    original_payload = deepcopy(registry.payload)
    config = export_adapter_config(registry, model_id)
    verification = {
        key: deepcopy(config[key])
        for key in (
            "experiment_id",
            "method",
            "base_model",
            "adapter_fingerprint",
            "manifest_fingerprint",
            "datasets",
        )
    }
    verification["passed"] = True
    report.update(
        model_id=model_id,
        source_repository=config["repository"],
        source_revision=config["revision"],
        destination_dataset=config["kaggle_dataset"],
        source_verification=deepcopy(verification),
        destination_verification=deepcopy(verification),
        lineage={
            "passed": True,
            "parent_experiment": config["parent_config"]["experiment_id"],
            "child_experiment": config["experiment_id"],
        },
    )
    updated = register_distribution(registry, model_id, report, "results/report.json")
    assert updated.get(model_id)["distribution_verified"] is True
    assert registry.payload == original_payload
    report["lineage"]["passed"] = False
    with pytest.raises(ValueError, match="Lineage"):
        validate_distribution(report, config)
