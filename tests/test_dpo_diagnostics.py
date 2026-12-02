import json
import math
from copy import deepcopy

import pytest

from alignlab.evaluation.dpo_diagnostics import (
    analyze_dpo,
    extract_curves,
    render_markdown,
    validate_report,
)


@pytest.fixture
def artifacts():
    config = {
        "training_examples": 2000,
        "validation_examples": 200,
        "max_steps": 200,
        "learning_rate": 5e-6,
        "beta": 0.1,
        "max_grad_norm": 1.0,
        "initial_loss_scale": 128.0,
    }

    experiment = {
        "schema_version": 1,
        "experiment_type": "frozen_dpo_hyperparameter_trial",
        "run_id": "synthetic-dpo-test",
        "trial_id": "baseline",
        "parent_id": "sft-pilot",
        "parent": {
            "experiment_id": "sft-test",
            "adapter_fingerprint": "a" * 64,
        },
        "configuration": config,
        "experiment_fingerprint": "b" * 64,
        "dataset_selection": {
            "selection_fingerprint": "c" * 64,
            "contamination_audit": {
                "comparison_count": 10,
                "passed": True,
            },
        },
    }

    preflight = {
        "run_id": experiment["run_id"],
        "trial_id": experiment["trial_id"],
        "experiment_fingerprint": experiment["experiment_fingerprint"],
        "parent": deepcopy(experiment["parent"]),
        "configuration": deepcopy(config),
        "training_examples": 2000,
        "validation_examples": 200,
        "initial_loss": math.log(2),
        "initial_metrics": {
            "eval_loss": math.log(2),
            "eval_rewards/accuracies": 0.0,
        },
        "configured_loss_scale": 128.0,
        "frozen_dataset_verification": {
            "selection_fingerprint": "c" * 64,
            "training_examples": 2000,
            "validation_examples": 200,
            "ordered_prompt_fingerprints_verified": True,
            "ordered_record_fingerprints_verified": True,
            "passed": True,
        },
        "passed": True,
    }

    report = {
        "schema_version": 1,
        "experiment_type": "dpo_hyperparameter_trial",
        "run_id": experiment["run_id"],
        "trial_id": experiment["trial_id"],
        "experiment_fingerprint": experiment["experiment_fingerprint"],
        "parent": deepcopy(experiment["parent"]),
        "configuration": deepcopy(config),
        "preflight": preflight,
        "global_step": 200,
        "expected_steps": 200,
        "final_loss_scale": 128.0,
        "policy_updated": True,
        "reference_unchanged": True,
        "training_audit_passed": True,
        "final_validation_metrics": {
            "eval_loss": 0.55,
            "eval_rewards/accuracies": 0.65,
            "eval_rewards/margins": 0.3,
        },
        "training_history": [
            {
                "step": 5,
                "loss": 0.69,
                "grad_norm": 1.4,
                "learning_rate": 5e-6,
            },
            {
                "step": 25,
                "eval_loss": 0.65,
                "eval_rewards/accuracies": 0.55,
                "eval_rewards/margins": 0.1,
            },
            {
                "step": 100,
                "loss": 0.60,
                "grad_norm": 0.8,
                "learning_rate": 2.5e-6,
            },
            {
                "step": 200,
                "loss": 0.52,
                "grad_norm": 0.5,
                "learning_rate": 0.0,
            },
            {
                "step": 200,
                "eval_loss": 0.55,
                "eval_rewards/accuracies": 0.65,
                "eval_rewards/margins": 0.3,
            },
            {
                "step": 200,
                "train_runtime": 2400.0,
                "train_samples_per_second": 0.333,
            },
        ],
        "passed": True,
    }

    return experiment, report


def test_valid_report(artifacts):
    assert validate_report(*artifacts)


def test_diagnostics(artifacts):
    result = analyze_dpo(*artifacts)

    assert result["passed"]
    assert result["validation"]["reward_accuracy"] == 0.65
    assert result["validation"]["final_loss"] == 0.55
    assert result["efficiency"]["optimizer_steps"] == 200
    assert result["efficiency"]["runtime_minutes"] == 40


def test_normalized_margin(artifacts):
    result = analyze_dpo(*artifacts)

    assert result["validation"]["beta_normalized_margin"] == pytest.approx(3.0)


def test_gradient_statistics(artifacts):
    result = analyze_dpo(*artifacts)

    stability = result["stability"]

    assert stability["logged_gradient_observations"] == 3
    assert stability["maximum_gradient_norm"] == 1.4
    assert stability["minimum_gradient_norm"] == 0.5
    assert stability["above_clipping_threshold"] == 1


@pytest.mark.parametrize(
    "field",
    [
        "policy_updated",
        "reference_unchanged",
        "training_audit_passed",
    ],
)
def test_runtime_audit_failure(artifacts, field):
    _, report = artifacts
    report[field] = False

    with pytest.raises(ValueError, match="Runtime audit"):
        analyze_dpo(*artifacts)


def test_incomplete_training(artifacts):
    _, report = artifacts
    report["global_step"] = 199

    with pytest.raises(ValueError, match="optimizer steps"):
        analyze_dpo(*artifacts)


def test_wrong_parent(artifacts):
    _, report = artifacts
    report["parent"]["adapter_fingerprint"] = "d" * 64

    with pytest.raises(ValueError, match="parent"):
        analyze_dpo(*artifacts)


def test_wrong_configuration(artifacts):
    _, report = artifacts
    report["configuration"]["beta"] = 0.5

    with pytest.raises(ValueError, match="configuration"):
        analyze_dpo(*artifacts)


def test_wrong_selection(artifacts):
    _, report = artifacts

    report["preflight"]["frozen_dataset_verification"]["selection_fingerprint"] = "d" * 64

    with pytest.raises(ValueError, match="selection fingerprint"):
        analyze_dpo(*artifacts)


def test_failed_dataset_verification(artifacts):
    _, report = artifacts

    report["preflight"]["frozen_dataset_verification"]["passed"] = False

    with pytest.raises(ValueError, match="frozen dataset"):
        analyze_dpo(*artifacts)


def test_contamination_failure(artifacts):
    experiment, _ = artifacts

    experiment["dataset_selection"]["contamination_audit"]["passed"] = False

    with pytest.raises(ValueError, match="contamination"):
        analyze_dpo(*artifacts)


def test_wrong_initial_loss(artifacts):
    _, report = artifacts
    report["preflight"]["initial_loss"] = 1.5

    with pytest.raises(ValueError, match="initial DPO loss"):
        analyze_dpo(*artifacts)


def test_nonfinite_gradient(artifacts):
    _, report = artifacts

    report["training_history"][0]["grad_norm"] = float("inf")

    with pytest.raises(ValueError, match="Nonfinite"):
        analyze_dpo(*artifacts)


def test_nonfinite_loss(artifacts):
    _, report = artifacts

    report["training_history"][0]["loss"] = float("nan")

    with pytest.raises(ValueError, match="Nonfinite"):
        analyze_dpo(*artifacts)


def test_invalid_accuracy(artifacts):
    _, report = artifacts

    report["final_validation_metrics"]["eval_rewards/accuracies"] = 1.5

    with pytest.raises(ValueError, match="Invalid accuracy"):
        analyze_dpo(*artifacts)


def test_loss_scale_warning(artifacts):
    _, report = artifacts
    report["final_loss_scale"] = 64.0

    result = analyze_dpo(*artifacts)

    assert "FP16 loss scale decreased" in result["warnings"]


def test_zero_gradient_warning(artifacts):
    _, report = artifacts
    report["training_history"][0]["grad_norm"] = 0.0

    result = analyze_dpo(*artifacts)

    assert "Zero logged gradient norm" in result["warnings"]


def test_negative_margin_warning(artifacts):
    _, report = artifacts

    report["final_validation_metrics"]["eval_rewards/margins"] = -0.2

    result = analyze_dpo(*artifacts)

    assert "Negative validation reward margin" in result["warnings"]


def test_missing_final_validation(artifacts):
    _, report = artifacts

    report["training_history"] = [
        entry
        for entry in report["training_history"]
        if not (entry["step"] == 200 and "eval_loss" in entry)
    ]

    with pytest.raises(ValueError, match="final validation"):
        analyze_dpo(*artifacts)


def test_duplicate_validation_observation(artifacts):
    _, report = artifacts

    report["training_history"].append(deepcopy(report["training_history"][-2]))

    curves = extract_curves(report["training_history"])

    assert len(curves["validation"]) == 2


def test_final_loss_mismatch(artifacts):
    _, report = artifacts

    report["final_validation_metrics"]["eval_loss"] = 0.45

    with pytest.raises(ValueError, match="validation loss mismatch"):
        analyze_dpo(*artifacts)


def test_json_serialization(artifacts):
    result = analyze_dpo(*artifacts)

    json.dumps(result, allow_nan=False)


def test_markdown(artifacts):
    result = analyze_dpo(*artifacts)
    markdown = render_markdown(result)

    assert "DPO Training Diagnostics" in markdown
    assert "65.00%" in markdown
    assert "40.00" in markdown


def test_inputs_unchanged(artifacts):
    original = deepcopy(artifacts)

    analyze_dpo(*artifacts)

    assert artifacts == original
