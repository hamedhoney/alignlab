import json
import math
from copy import deepcopy
from xml.etree import ElementTree

import pytest

from alignlab.evaluation.sft_diagnostics import (
    analyze_sft,
    extract_history,
    reduction_percent,
    render_markdown,
    render_svg,
    validate_report,
)


@pytest.fixture
def artifacts():
    config = {
        "training_examples": 2000,
        "validation_examples": 200,
        "estimated_steps": 250,
        "initial_loss_scale": 128.0,
        "num_train_epochs": 1,
        "max_grad_norm": 1.0,
    }

    experiment = {
        "run_id": "sft-pilot-12345-1",
        "profile": "pilot",
        "configuration": config,
    }

    preflight = {
        "schema_version": 1,
        "run_id": experiment["run_id"],
        "profile": "pilot",
        "training_examples": 2000,
        "validation_examples": 200,
        "trainable_parameters": 17432576,
        "configured_loss_scale": 128.0,
        "passed": True,
    }

    report = {
        "schema_version": 1,
        "experiment_type": "profiled_sft_training",
        "run_id": experiment["run_id"],
        "profile": "pilot",
        "configuration": deepcopy(config),
        "preflight": deepcopy(preflight),
        "global_step": 250,
        "expected_steps": 250,
        "final_validation_metrics": {
            "eval_loss": 1.2,
            "eval_mean_token_accuracy": 0.68,
            "epoch": 1.0,
        },
        "training_history": [
            {
                "step": 10,
                "loss": 2.6,
                "grad_norm": 4.0,
                "learning_rate": 0.0001,
            },
            {
                "step": 50,
                "loss": 1.5,
                "grad_norm": 0.8,
                "learning_rate": 0.00008,
            },
            {
                "step": 50,
                "eval_loss": 1.4,
                "eval_mean_token_accuracy": 0.64,
            },
            {
                "step": 250,
                "loss": 1.1,
                "grad_norm": 0.6,
                "learning_rate": 0.0,
            },
            {
                "step": 250,
                "eval_loss": 1.2,
                "eval_mean_token_accuracy": 0.68,
            },
            {
                "step": 250,
                "train_runtime": 1500.0,
                "train_loss": 1.3,
                "train_samples_per_second": 1.333,
            },
        ],
        "final_loss_scale": 128.0,
        "passed": True,
    }

    return report, preflight, experiment


def test_valid_report(artifacts):
    validate_report(*artifacts)


def test_analysis(artifacts):
    result = analyze_sft(*artifacts)

    assert result["passed"]
    assert result["training"]["optimizer_steps"] == 250
    assert result["training"]["examples"] == 2000
    assert result["validation"]["final_loss"] == 1.2
    assert result["validation"]["token_accuracy"] == 0.68
    assert result["efficiency"]["runtime_minutes"] == 25


def test_perplexity(artifacts):
    result = analyze_sft(*artifacts)

    assert result["validation"]["perplexity"] == pytest.approx(math.exp(1.2))


def test_loss_reduction(artifacts):
    result = analyze_sft(*artifacts)

    assert result["validation"]["loss_reduction_percent"] == pytest.approx(100 * (1.4 - 1.2) / 1.4)


def test_gradient_statistics(artifacts):
    result = analyze_sft(*artifacts)

    stability = result["stability"]

    assert stability["logged_gradient_observations"] == 3
    assert stability["maximum_gradient_norm"] == 4.0
    assert stability["minimum_gradient_norm"] == 0.6
    assert stability["above_clipping_threshold"] == 1


def test_duplicate_validation_checkpoint(artifacts):
    report, _, _ = artifacts

    report["training_history"].append(
        {
            "step": 250,
            "eval_loss": 1.2,
            "eval_mean_token_accuracy": 0.68,
        }
    )

    history = extract_history(report["training_history"])

    assert len(history["validation"]) == 2


def test_failed_report(artifacts):
    report, _, _ = artifacts

    report["passed"] = False

    with pytest.raises(ValueError, match="report failed"):
        analyze_sft(*artifacts)


def test_wrong_run(artifacts):
    report, _, _ = artifacts

    report["run_id"] = "stale-run"

    with pytest.raises(ValueError, match="identity mismatch"):
        analyze_sft(*artifacts)


def test_incomplete_training(artifacts):
    report, _, _ = artifacts

    report["global_step"] = 249

    with pytest.raises(ValueError, match="Incomplete training"):
        analyze_sft(*artifacts)


def test_wrong_dataset_size(artifacts):
    report, preflight, _ = artifacts

    preflight["training_examples"] = 100

    report["preflight"] = deepcopy(preflight)

    with pytest.raises(ValueError, match="Dataset size mismatch"):
        analyze_sft(*artifacts)


def test_nonfinite_loss(artifacts):
    report, _, _ = artifacts

    report["training_history"][0]["loss"] = float("nan")

    with pytest.raises(ValueError, match="Nonfinite"):
        analyze_sft(*artifacts)


def test_nonfinite_gradient(artifacts):
    report, _, _ = artifacts

    report["training_history"][0]["grad_norm"] = float("inf")

    with pytest.raises(ValueError, match="Nonfinite"):
        analyze_sft(*artifacts)


def test_invalid_accuracy(artifacts):
    report, _, _ = artifacts

    report["final_validation_metrics"]["eval_mean_token_accuracy"] = 1.5

    with pytest.raises(ValueError, match="Invalid token accuracy"):
        analyze_sft(*artifacts)


def test_loss_scale_reduction_warning(artifacts):
    report, _, _ = artifacts

    report["final_loss_scale"] = 64.0

    result = analyze_sft(*artifacts)

    assert "FP16 loss scale decreased" in result["warnings"]


def test_zero_gradient_warning(artifacts):
    report, _, _ = artifacts

    report["training_history"][0]["grad_norm"] = 0.0

    result = analyze_sft(*artifacts)

    assert "Zero gradient norm observed" in result["warnings"]


def test_final_validation_mismatch(artifacts):
    report, _, _ = artifacts

    report["final_validation_metrics"]["eval_loss"] = 1.3

    with pytest.raises(ValueError, match="Final validation loss mismatch"):
        analyze_sft(*artifacts)


def test_json_serialization(artifacts):
    result = analyze_sft(*artifacts)

    json.dumps(result, allow_nan=False)


def test_markdown(artifacts):
    result = analyze_sft(*artifacts)

    markdown = render_markdown(result)

    assert "SFT Training Diagnostics" in markdown
    assert "2,000" in markdown
    assert "68.00%" in markdown


def test_svg(artifacts):
    result = analyze_sft(*artifacts)

    svg = render_svg(result)

    root = ElementTree.fromstring(svg)

    assert root.tag.endswith("svg")
    assert "Gradient norm" in svg
    assert "Learning rate" in svg


def test_zero_baseline():
    assert reduction_percent(0, 1) is None


def test_negative_reduction():
    assert reduction_percent(1, 2) == -100
