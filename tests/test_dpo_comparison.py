import json
from copy import deepcopy

import pytest

from alignlab.evaluation.dpo_comparison import (
    compare_experiments,
    pareto_frontier,
    render_markdown,
    shared_configuration,
    validate_compatibility,
    validate_diagnostics,
)


def make_report(
    trial_id,
    accuracy,
    margin,
    beta=0.1,
    learning_rate=5e-6,
    runtime=2400.0,
):
    """Create a synthetic diagnostics report."""
    return {
        "schema_version": 1,
        "experiment_type": "dpo_diagnostics",
        "run_id": f"synthetic-{trial_id}",
        "trial_id": trial_id,
        "parent_id": "sft-pilot",
        "experiment_fingerprint": f"fingerprint-{trial_id}",
        "selection_fingerprint": "a" * 64,
        "configuration": {
            "learning_rate": learning_rate,
            "beta": beta,
            "training_examples": 2000,
            "validation_examples": 200,
            "max_steps": 200,
            "seed": 42,
            "max_length": 1024,
            "initial_loss_scale": 128.0,
        },
        "validation": {
            "reward_accuracy": accuracy,
            "reward_margin": margin,
            "beta_normalized_margin": margin / beta,
            "final_loss": 0.55,
        },
        "stability": {
            "policy_updated": True,
            "reference_unchanged": True,
            "training_audit_passed": True,
            "initial_loss_scale": 128.0,
            "final_loss_scale": 128.0,
        },
        "efficiency": {
            "optimizer_steps": 200,
            "runtime_seconds": runtime,
        },
        "warnings": [],
        "passed": True,
    }


@pytest.fixture
def reports():
    return [
        make_report(
            "baseline",
            0.60,
            0.20,
        ),
        make_report(
            "lr-medium",
            0.65,
            0.30,
            learning_rate=1e-5,
            runtime=2500,
        ),
        make_report(
            "beta-high",
            0.62,
            1.00,
            beta=0.5,
            learning_rate=1e-5,
            runtime=2300,
        ),
    ]


def test_valid_diagnostics(reports):
    assert validate_diagnostics(reports[0])


def test_shared_configuration(reports):
    config = shared_configuration(reports[0]["configuration"])

    assert "learning_rate" not in config
    assert "beta" not in config
    assert config["seed"] == 42


def test_compatible_reports(reports):
    identity = validate_compatibility(reports)

    assert identity["parent_id"] == "sft-pilot"


def test_ranking(reports):
    result = compare_experiments(reports)

    assert result["ranked_trials"][0]["trial_id"] == "lr-medium"
    assert result["selected_trial"] == "lr-medium"


def test_baseline_improvement(reports):
    result = compare_experiments(reports)

    best = result["ranked_trials"][0]

    assert best["accuracy_change_pp"] == pytest.approx(5.0)


def test_runtime_ratio(reports):
    result = compare_experiments(reports)

    best = result["ranked_trials"][0]

    assert best["runtime_ratio"] == pytest.approx(2500 / 2400)


def test_incomplete_sweep(reports):
    result = compare_experiments(
        reports,
        expected_trials=[
            "baseline",
            "lr-medium",
            "beta-high",
            "beta-low",
        ],
    )

    assert result["sweep_complete"] is False
    assert result["missing_trials"] == ["beta-low"]
    assert result["selected_trial"] is None
    assert result["provisional_best_trial"] == "lr-medium"


def test_missing_baseline(reports):
    result = compare_experiments(reports[1:])

    assert result["baseline_available"] is False
    assert result["selected_trial"] is None


def test_unexpected_trial(reports):
    with pytest.raises(ValueError, match="Unexpected trials"):
        compare_experiments(
            reports,
            expected_trials=["baseline"],
        )


def test_empty_reports():
    with pytest.raises(ValueError, match="No DPO"):
        compare_experiments([])


def test_parent_mismatch(reports):
    reports[1]["parent_id"] = "sft-research"

    with pytest.raises(ValueError, match="Incompatible"):
        compare_experiments(reports)


def test_selection_mismatch(reports):
    reports[1]["selection_fingerprint"] = "b" * 64

    with pytest.raises(ValueError, match="Incompatible"):
        compare_experiments(reports)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", 123),
        ("max_length", 512),
        ("training_examples", 1000),
        ("validation_examples", 100),
    ],
)
def test_shared_configuration_mismatch(reports, field, value):
    reports[1]["configuration"][field] = value

    with pytest.raises(ValueError, match="Incompatible"):
        compare_experiments(reports)


def test_duplicate_run(reports):
    reports[1]["run_id"] = reports[0]["run_id"]

    with pytest.raises(ValueError, match="Duplicate experiment run"):
        compare_experiments(reports)


def test_duplicate_trial(reports):
    reports[1]["trial_id"] = reports[0]["trial_id"]

    with pytest.raises(ValueError, match="Duplicate trial"):
        compare_experiments(reports)


def test_duplicate_fingerprint(reports):
    reports[1]["experiment_fingerprint"] = reports[0]["experiment_fingerprint"]

    with pytest.raises(ValueError, match="Duplicate experiment fingerprint"):
        compare_experiments(reports)


def test_failed_diagnostics(reports):
    reports[0]["passed"] = False

    with pytest.raises(ValueError, match="verification failed"):
        compare_experiments(reports)


@pytest.mark.parametrize(
    "field",
    [
        "policy_updated",
        "reference_unchanged",
        "training_audit_passed",
    ],
)
def test_failed_runtime_audit(reports, field):
    reports[0]["stability"][field] = False

    with pytest.raises(ValueError, match="Runtime audit"):
        compare_experiments(reports)


def test_invalid_accuracy(reports):
    reports[0]["validation"]["reward_accuracy"] = 1.5

    with pytest.raises(ValueError, match="Invalid reward accuracy"):
        compare_experiments(reports)


def test_nonfinite_margin(reports):
    reports[0]["validation"]["reward_margin"] = float("nan")

    with pytest.raises(ValueError, match="Nonfinite"):
        compare_experiments(reports)


def test_wrong_normalized_margin(reports):
    reports[0]["validation"]["beta_normalized_margin"] = 999

    with pytest.raises(ValueError, match="Incorrect normalized"):
        compare_experiments(reports)


def test_incomplete_training(reports):
    reports[0]["efficiency"]["optimizer_steps"] = 199

    with pytest.raises(ValueError, match="Incomplete optimizer"):
        compare_experiments(reports)


def test_invalid_runtime(reports):
    reports[0]["efficiency"]["runtime_seconds"] = 0

    with pytest.raises(ValueError, match="Invalid runtime"):
        compare_experiments(reports)


def test_normalized_margin_tiebreak():
    reports = [
        make_report("baseline", 0.65, 0.2),
        make_report("beta-high", 0.65, 0.5, beta=0.5),
    ]

    result = compare_experiments(reports)

    assert result["selected_trial"] == "baseline"


def test_runtime_tiebreak():
    reports = [
        make_report("baseline", 0.65, 0.2, runtime=2400),
        make_report("lr-medium", 0.65, 0.2, runtime=2000),
    ]

    result = compare_experiments(reports)

    assert result["selected_trial"] == "lr-medium"


def test_raw_loss_not_used(reports):
    reports[0]["validation"]["final_loss"] = 0.01

    result = compare_experiments(reports)

    assert result["selected_trial"] == "lr-medium"


def test_pareto_frontier():
    trials = [
        {
            "trial_id": "dominated",
            "reward_accuracy": 0.5,
            "beta_normalized_margin": 1.0,
            "runtime_seconds": 3000,
        },
        {
            "trial_id": "better",
            "reward_accuracy": 0.7,
            "beta_normalized_margin": 2.0,
            "runtime_seconds": 2000,
        },
    ]

    assert pareto_frontier(trials) == ["better"]


def test_deterministic_comparison(reports):
    first = compare_experiments(reports)

    second = compare_experiments(list(reversed(reports)))

    assert first == second


def test_input_unchanged(reports):
    original = deepcopy(reports)

    compare_experiments(reports)

    assert reports == original


def test_json_serialization(reports):
    result = compare_experiments(reports)

    json.dumps(result, allow_nan=False)


def test_markdown(reports):
    result = compare_experiments(reports)

    markdown = render_markdown(result)

    assert "DPO Hyperparameter Comparison" in markdown
    assert "65.00%" in markdown
    assert "lr-medium" in markdown


def test_held_out_benchmark_excluded(reports):
    result = compare_experiments(reports)

    assert result["selection_protocol"]["held_out_benchmark_used"] is False

    assert result["selection_protocol"]["raw_dpo_loss_used_for_ranking"] is False
