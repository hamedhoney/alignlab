"""Regression tests for DPO learning curve summaries."""

import pytest

from alignlab.evaluation.dpo_dynamics import analyze


@pytest.fixture
def report():
    return {
        "passed": True,
        "run_id": "test",
        "stability": {},
        "configuration": {"eval_steps": 25, "max_steps": 75, "save_steps": 50},
        "validation": {"reward_accuracy": 0.7},
        "curves": {
            "training": [],
            "gradients": [],
            "validation": [
                {"step": 25, "loss": 0.6, "reward_accuracy": 0.8, "reward_margin": 0.1},
                {"step": 50, "loss": 0.5, "reward_accuracy": 0.8, "reward_margin": 0.2},
                {"step": 75, "loss": 0.4, "reward_accuracy": 0.7, "reward_margin": 0.3},
            ],
        },
    }


def test_peak(report):
    result = analyze(report)
    assert result["peak_steps"] == [25, 50]
    assert result["scheduled_peak_checkpoints"] == [50]
    assert result["checkpoint_availability"] == "unverified"
    assert result["peak_to_final_pp"] == pytest.approx(10)


def test_incomplete(report):
    report["curves"]["validation"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        analyze(report)


def test_nonfinite(report):
    report["curves"]["validation"][0]["loss"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        analyze(report)


def test_unverified(report):
    report["passed"] = False
    with pytest.raises(ValueError, match="Unverified"):
        analyze(report)
