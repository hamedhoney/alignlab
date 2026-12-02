from copy import deepcopy
from pathlib import Path

import pytest

from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/model-registry.json"


@pytest.fixture
def registry():
    return ModelRegistry.load(REGISTRY)


def test_registry_valid(registry):
    registry.validate()


def test_base_model(registry):
    base = registry.base_model("sft-pilot")

    assert base["id"] == "Qwen/Qwen3-1.7B"
    assert len(base["revision"]) == 40


def test_sft_lineage(registry):
    assert registry.lineage("sft-pilot") == [
        "qwen3-base",
        "sft-pilot",
    ]


def test_dpo_lineage(registry):
    assert registry.lineage("dpo-smoke") == [
        "qwen3-base",
        "sft-smoke",
        "dpo-smoke",
    ]


def test_verified_models(registry):
    assert "sft-smoke" in registry.verified_models("sft")
    assert "sft-pilot" in registry.verified_models("sft")


def test_unknown_model(registry):
    with pytest.raises(KeyError, match="Unknown"):
        registry.get("unknown")


def test_invalid_revision(registry):
    payload = deepcopy(registry.payload)

    payload["models"]["sft-pilot"]["revision"] = "main"

    with pytest.raises(ValueError, match="revision"):
        ModelRegistry(payload)


def test_invalid_fingerprint(registry):
    payload = deepcopy(registry.payload)

    payload["models"]["sft-pilot"]["adapter_fingerprint"] = "bad"

    with pytest.raises(ValueError, match="adapter_fingerprint"):
        ModelRegistry(payload)


def test_missing_parent(registry):
    payload = deepcopy(registry.payload)

    payload["models"]["sft-pilot"]["parent"] = "unknown"

    with pytest.raises(ValueError, match="Missing parent"):
        ModelRegistry(payload)


def test_invalid_parent_method(registry):
    payload = deepcopy(registry.payload)

    payload["models"]["dpo-smoke"]["parent"] = "qwen3-base"

    with pytest.raises(ValueError, match="Invalid parent"):
        ModelRegistry(payload)


def test_invalid_dataset_size(registry):
    payload = deepcopy(registry.payload)

    payload["models"]["sft-pilot"]["training_examples"] = 0

    with pytest.raises(ValueError, match="positive integer"):
        ModelRegistry(payload)


def test_export_smoke(registry):
    config = registry.export_sft_config("sft-smoke")

    assert config["training_examples"] == 100
    assert config["method"] == "sft"
    assert config["base_model"]["id"] == "Qwen/Qwen3-1.7B"


def test_export_pilot(registry):
    config = registry.export_sft_config("sft-pilot")

    assert config["training_examples"] == 2000
    assert config["validation_examples"] == 200


def test_export_unverified_rejected(registry):
    payload = deepcopy(registry.payload)

    model = payload["models"]["sft-research"]
    model["status"] = "training"
    model["distribution_verified"] = False

    pending = ModelRegistry(payload)

    with pytest.raises(ValueError, match="not verified"):
        pending.export_sft_config("sft-research")


def test_export_dpo_rejected(registry):
    with pytest.raises(ValueError, match="SFT"):
        registry.export_sft_config("dpo-smoke")


def test_summary(registry):
    summary = registry.summary()

    assert summary["total_models"] == len(registry.models)
    assert summary["methods"]["base"] == 1
    assert summary["statuses"]["verified"] >= 2


def test_save_and_reload(registry, tmp_path):
    path = tmp_path / "registry.json"

    registry.save(path)

    loaded = ModelRegistry.load(path)

    assert loaded.payload == registry.payload


def test_get_returns_copy(registry):
    model = registry.get("sft-pilot")
    model["training_examples"] = 1

    assert registry.get("sft-pilot")["training_examples"] == 2000


def make_publication(registry):
    verification = {
        "experiment_id": "sft-aaaaaaaaaaaa",
        "method": "sft",
        "base_model": registry.base_model("sft-research"),
        "adapter_fingerprint": "a" * 64,
        "manifest_fingerprint": "b" * 64,
        "datasets": {
            "training": {"num_examples": 10000},
            "validation": {"num_examples": 500},
        },
        "passed": True,
    }

    return {
        "method": "sft",
        "repository": "example/research",
        "revision": "c" * 40,
        "local_verification": deepcopy(verification),
        "remote_verification": deepcopy(verification),
        "passed": True,
    }


def test_register_publication(registry):
    report = make_publication(registry)

    registry.register_publication(
        "sft-research",
        report,
        "example/research-adapter",
    )

    model = registry.get("sft-research")

    assert model["status"] == "verified"
    assert model["adapter_fingerprint"] == "a" * 64
    assert model["distribution_verified"] is False


def test_failed_publication_rejected(registry):
    report = make_publication(registry)
    report["passed"] = False

    with pytest.raises(ValueError, match="verification failed"):
        registry.register_publication(
            "sft-research",
            report,
            "example/research-adapter",
        )


def test_publication_mismatch_rejected(registry):
    report = make_publication(registry)

    report["remote_verification"]["adapter_fingerprint"] = "d" * 64

    with pytest.raises(ValueError, match="verification differ"):
        registry.register_publication(
            "sft-research",
            report,
            "example/research-adapter",
        )


def test_publication_dataset_mismatch(registry):
    report = make_publication(registry)

    for key in (
        "local_verification",
        "remote_verification",
    ):
        report[key]["datasets"]["training"]["num_examples"] = 100

    with pytest.raises(ValueError, match="Dataset size mismatch"):
        registry.register_publication(
            "sft-research",
            report,
            "example/research-adapter",
        )


def test_verified_identity_cannot_be_replaced(registry):
    report = make_publication(registry)

    registry.register_publication(
        "sft-research",
        report,
        "example/research-adapter",
    )

    report["revision"] = "d" * 40

    with pytest.raises(ValueError, match="Cannot replace"):
        registry.register_publication(
            "sft-research",
            report,
            "example/research-adapter",
        )


def test_failed_registration_preserves_registry(registry):
    before = deepcopy(registry.payload)
    report = make_publication(registry)

    report["revision"] = "main"

    with pytest.raises(ValueError):
        registry.register_publication(
            "sft-research",
            report,
            "example/research-adapter",
        )

    assert registry.payload == before
