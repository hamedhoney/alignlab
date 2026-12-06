from copy import deepcopy
from pathlib import Path

import pytest

from alignlab.evaluation.dpo_sweep import (
    DPOSweep,
    canonical_hash,
    validate_configuration,
    validate_trial_id,
)
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sweep():
    return DPOSweep.load(ROOT / "configs/dpo-sweep.json")


@pytest.fixture
def registry():
    return ModelRegistry.load(ROOT / "configs/model-registry.json")


def test_sweep_valid(sweep):
    sweep.validate()


def test_trial_count(sweep):
    assert len(sweep.list_trials()) == 6


@pytest.mark.parametrize(
    ("trial", "learning_rate", "beta"),
    [
        ("baseline", 5e-6, 0.1),
        ("lr-medium", 1e-5, 0.1),
        ("lr-high", 2e-5, 0.1),
        ("beta-low", 1e-5, 0.05),
        ("beta-medium", 1e-5, 0.2),
        ("beta-high", 1e-5, 0.5),
    ],
)
def test_trial_configuration(sweep, trial, learning_rate, beta):
    config = sweep.get_trial(trial)

    assert config["learning_rate"] == learning_rate
    assert config["beta"] == beta
    assert config["max_steps"] == 200
    assert config["initial_loss_scale"] == 128.0
    assert config["seed"] == 42


def test_unknown_trial(sweep):
    with pytest.raises(KeyError, match="Unknown"):
        sweep.get_trial("unknown")


@pytest.mark.parametrize(
    "trial_id",
    ["../unsafe", "dpo/trial", "", "DPO"],
)
def test_invalid_trial_id(trial_id):
    with pytest.raises(ValueError, match="identifier"):
        validate_trial_id(trial_id)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("learning_rate", 0),
        ("learning_rate", float("nan")),
        ("beta", 0),
        ("beta", -1),
        ("max_steps", 0),
        ("training_examples", -1),
        ("validation_examples", 0),
        ("initial_loss_scale", 0),
        ("initial_loss_scale", 100000),
        ("max_grad_norm", 0),
        ("warmup_ratio", 1),
        ("max_prompt_length", 2048),
        ("eval_steps", 300),
        ("save_steps", 300),
        ("eval_steps", 30),
        ("seed", -1),
    ],
)
def test_invalid_configuration(sweep, field, value):
    config = sweep.get_trial("baseline")

    config[field] = value

    with pytest.raises(ValueError):
        validate_configuration(config)


def test_duplicate_trial_rejected(sweep):
    payload = deepcopy(sweep.payload)

    payload["trials"]["duplicate"] = deepcopy(payload["trials"]["baseline"])

    with pytest.raises(ValueError, match="Duplicate"):
        DPOSweep(payload)


def test_unexpected_override_rejected(sweep):
    payload = deepcopy(sweep.payload)

    payload["trials"]["baseline"]["seed"] = 123

    with pytest.raises(ValueError, match="Unexpected"):
        DPOSweep(payload)


def test_fingerprint_deterministic():
    first = {"beta": 0.1, "learning_rate": 1e-5}
    second = {"learning_rate": 1e-5, "beta": 0.1}

    assert canonical_hash(first) == canonical_hash(second)


def test_fingerprint_changes(sweep):
    baseline = sweep.get_trial("baseline")
    medium = sweep.get_trial("lr-medium")

    assert canonical_hash(baseline) != canonical_hash(medium)


def test_unique_trial_fingerprints(sweep):
    fingerprints = {trial["configuration_fingerprint"] for trial in sweep.list_trials()}

    assert len(fingerprints) == 6


def test_trial_returns_copy(sweep):
    config = sweep.get_trial("baseline")

    config["beta"] = 2

    assert sweep.get_trial("baseline")["beta"] == 0.1


def test_pilot_parent(sweep, registry):
    parent = sweep.resolve_parent(
        registry,
        "sft-pilot",
    )

    assert parent["model_id"] == "sft-pilot"
    assert len(parent["revision"]) == 40
    assert len(parent["adapter_fingerprint"]) == 64


def test_unverified_parent(sweep, registry):
    payload = deepcopy(registry.payload)

    model = payload["models"]["sft-research"]

    model["status"] = "training"
    model["distribution_verified"] = False

    # Remove descendants from the synthetic pending registry.
    descendants = {"sft-research"}

    while True:
        discovered = {
            model_id
            for model_id, model in payload["models"].items()
            if model.get("parent") in descendants
        }

        if discovered.issubset(descendants):
            break

        descendants.update(discovered)

    for model_id in descendants - {"sft-research"}:
        del payload["models"][model_id]

    pending = ModelRegistry(payload)

    with pytest.raises(ValueError, match="not verified"):
        sweep.resolve_parent(
            pending,
            "sft-research",
        )


def test_undistributed_parent(sweep, registry):
    payload = deepcopy(registry.payload)

    payload["models"]["sft-pilot"]["distribution_verified"] = False

    pending = ModelRegistry(payload)

    with pytest.raises(ValueError, match="distribution"):
        sweep.resolve_parent(
            pending,
            "sft-pilot",
        )


def test_base_parent_rejected(sweep, registry):
    with pytest.raises(ValueError, match="SFT parent"):
        sweep.resolve_parent(
            registry,
            "qwen3-base",
        )


def test_pending_research_plan(sweep, registry):
    payload = deepcopy(registry.payload)

    payload["models"]["sft-research"]["status"] = "training"
    payload["models"]["sft-research"]["distribution_verified"] = False

    # Remove descendants from the synthetic pending registry.
    descendants = {"sft-research"}

    while True:
        discovered = {
            model_id
            for model_id, model in payload["models"].items()
            if model.get("parent") in descendants
        }

        if discovered.issubset(descendants):
            break

        descendants.update(discovered)

    for model_id in descendants - {"sft-research"}:
        del payload["models"][model_id]

    pending = ModelRegistry(payload)

    plan = sweep.build_plan(
        pending,
        "sft-research",
    )

    assert plan["parent_ready"] is False
    assert plan["gpu_submission_enabled"] is False
    assert plan["trial_count"] == 6

    assert all(trial["experiment_fingerprint"] is None for trial in plan["trials"])


def test_verified_pilot_plan(sweep, registry):
    plan = sweep.build_plan(
        registry,
        "sft-pilot",
    )

    assert plan["parent_ready"] is True
    assert plan["gpu_submission_enabled"] is False

    assert all(trial["experiment_fingerprint"] for trial in plan["trials"])


def test_effective_batch_size(sweep, registry):
    plan = sweep.build_plan(
        registry,
        "sft-pilot",
    )

    assert all(trial["effective_batch_size"] == 4 for trial in plan["trials"])


def test_runtime_estimate(sweep, registry):
    plan = sweep.build_plan(
        registry,
        "sft-pilot",
    )

    assert plan["estimated_total_gpu_hours"] == pytest.approx(3.89)


def test_benchmark_excluded_from_selection(sweep, registry):
    plan = sweep.build_plan(
        registry,
        "sft-pilot",
    )

    protocol = plan["selection_protocol"]

    assert protocol["use_test_benchmark_for_selection"] is False
    assert protocol["require_runtime_audit"] is True


def test_parent_changes_experiment_identity(sweep, registry):
    smoke = sweep.build_plan(
        registry,
        "sft-smoke",
    )

    pilot = sweep.build_plan(
        registry,
        "sft-pilot",
    )

    assert (
        smoke["trials"][0]["experiment_fingerprint"] != pilot["trials"][0]["experiment_fingerprint"]
    )
