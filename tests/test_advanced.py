import pytest

from alignlab.evaluation.advanced import (
    analyze_advanced,
    bootstrap_mean_ci,
    exact_mcnemar,
    percentile_interval,
)


def test_mcnemar_no_disagreements():
    assert exact_mcnemar(0, 0) == 1.0


def test_mcnemar_all_one_direction():
    assert exact_mcnemar(0, 6) == pytest.approx(0.03125)
    assert exact_mcnemar(6, 0) == pytest.approx(0.03125)


def test_bootstrap_constant():
    assert bootstrap_mean_ci([2.0] * 8, iterations=100, seed=42) == [2.0, 2.0]


def test_quantile():
    assert percentile_interval([3.0] * 10) == [3.0, 3.0]


def test_invalid_counts():
    with pytest.raises(ValueError):
        exact_mcnemar(-1, 2)


def test_valid_small_report():
    def model(flags):
        rows = [
            {
                "index": i,
                "chosen_logprob": float(int(flag)),
                "rejected_logprob": 0.0 if flag else 1.0,
                "margin": 1.0 if flag else -1.0,
                "correct": flag,
            }
            for i, flag in enumerate(flags)
        ]
        return {"per_example": rows, "preference_accuracy": sum(flags) / len(flags)}

    report = {"examples": 3, "base": model([True, False, True]), "sft": model([True, True, True])}
    result = analyze_advanced(report, iterations=100)
    assert result["comparisons"]["sft_minus_base"]["improved_indices"] == [1]
