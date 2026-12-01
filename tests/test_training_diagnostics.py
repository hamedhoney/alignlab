import pytest

from alignlab.training_diagnostics import (
    build_training_diagnostics,
    extract_series,
    finite_number,
    summarize_gradients,
    summarize_series,
)


def make_audit():
    return {
        "schema_version": 1,
        "passed": True,
        "global_step": 20,
        "initialization": {"passed": True},
        "trainability": {"passed": True},
        "optimizer": {"passed": True},
        "reference": {"passed": True},
        "gradients": [
            {
                "step": step,
                "global_gradient_norm": 0.5,
                "nonfinite_gradient_tensors": 0,
                "passed": True,
            }
            for step in range(1, 21)
        ],
        "updates": {
            "policy_updated": True,
            "reference_unchanged": True,
            "policy": {
                "relative_update_norm": 0.001,
                "changed_elements": 100,
            },
            "reference": {
                "relative_update_norm": 0.0,
                "changed_elements": 0,
            },
        },
        "training_history": [
            {
                "step": 1,
                "loss": 0.693,
                "rewards/margins": 0.0,
            },
            {
                "step": 10,
                "loss": 0.62,
                "rewards/margins": 0.1,
                "eval_loss": 0.65,
            },
            {
                "step": 20,
                "loss": 0.55,
                "rewards/margins": 0.2,
                "eval_loss": 0.60,
            },
        ],
    }


def test_finite_number():
    assert finite_number(1)
    assert finite_number(0.5)
    assert not finite_number(True)
    assert not finite_number(None)
    assert not finite_number(float("nan"))
    assert not finite_number(float("inf"))


def test_extract_series():
    points = extract_series(
        [
            {"step": 2, "loss": 0.6},
            {"step": 1, "loss": 0.7},
            {"step": 3, "eval_loss": 0.5},
        ],
        "loss",
    )

    assert points == [
        {"step": 1, "value": 0.7},
        {"step": 2, "value": 0.6},
    ]


def test_duplicate_steps():
    points = extract_series(
        [
            {"step": 1, "loss": 0.7},
            {"step": 1, "loss": 0.6},
        ],
        "loss",
    )

    assert points == [{"step": 1, "value": 0.6}]


def test_nonfinite_metric_rejected():
    with pytest.raises(ValueError, match="Nonfinite"):
        extract_series(
            [{"step": 1, "loss": float("nan")}],
            "loss",
        )


def test_invalid_step():
    with pytest.raises(ValueError, match="Invalid step"):
        extract_series(
            [{"step": -1, "loss": 0.5}],
            "loss",
        )


def test_empty_series():
    assert summarize_series([]) is None


def test_series_summary():
    result = summarize_series(
        [
            {"step": 1, "value": 0.8},
            {"step": 2, "value": 0.6},
        ]
    )

    assert result["initial"] == 0.8
    assert result["final"] == 0.6
    assert result["change"] == pytest.approx(-0.2)
    assert result["relative_change"] == pytest.approx(-0.25)


def test_zero_initial_value():
    result = summarize_series(
        [
            {"step": 1, "value": 0.0},
            {"step": 2, "value": 0.2},
        ]
    )

    assert result["relative_change"] is None


def test_healthy_training():
    result = build_training_diagnostics(make_audit())

    assert result["passed"]
    assert not result["warnings"]
    assert result["global_step"] == 20


def test_missing_gradients():
    audit = make_audit()
    audit["gradients"] = []

    result = build_training_diagnostics(audit)

    assert not result["passed"]
    assert any(warning["code"] == "missing_gradients" for warning in result["warnings"])


def test_zero_gradients():
    audit = make_audit()
    audit["gradients"][0]["global_gradient_norm"] = 0

    result = summarize_gradients(audit["gradients"])

    assert not result["passed"]
    assert result["zero_gradient_steps"] == [1]


def test_nonfinite_gradients():
    audit = make_audit()
    audit["gradients"][0]["global_gradient_norm"] = float("inf")

    result = summarize_gradients(audit["gradients"])

    assert not result["passed"]
    assert result["nonfinite_gradient_steps"] == [1]


def test_reference_changed():
    audit = make_audit()
    audit["updates"]["reference_unchanged"] = False

    result = build_training_diagnostics(audit)

    assert not result["passed"]
    assert any(warning["code"] == "reference_changed" for warning in result["warnings"])


def test_unchanged_policy():
    audit = make_audit()
    audit["updates"]["policy_updated"] = False

    result = build_training_diagnostics(audit)

    assert not result["passed"]


def test_weak_reward_separation():
    audit = make_audit()

    audit["training_history"][-1]["rewards/margins"] = -0.1

    result = build_training_diagnostics(audit)

    assert result["passed"]
    assert any(warning["code"] == "weak_reward_separation" for warning in result["warnings"])


def test_possible_overfitting():
    audit = make_audit()

    audit["training_history"][0]["eval_loss"] = 0.60
    audit["training_history"][1]["eval_loss"] = 0.65
    audit["training_history"][2]["eval_loss"] = 0.75

    result = build_training_diagnostics(audit)

    assert any(warning["code"] == "possible_overfitting" for warning in result["warnings"])


def test_missing_reference_audit():
    audit = make_audit()
    del audit["reference"]

    result = build_training_diagnostics(audit)

    assert not result["passed"]


def test_unsupported_schema():
    audit = make_audit()
    audit["schema_version"] = 999

    with pytest.raises(ValueError, match="Unsupported"):
        build_training_diagnostics(audit)
