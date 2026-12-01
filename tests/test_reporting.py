import pytest

from alignlab.evaluation.reporting import (
    build_benchmark_report,
    compare_models,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap,
    quantile,
    summarize_model,
    validate_rows,
    wilson_interval,
)


def make_rows(correct):
    return [
        {
            "index": index,
            "correct": value,
            "margin": 0.5 if value else -0.5,
        }
        for index, value in enumerate(correct)
    ]


def make_report():
    report = {
        "evaluation_schema_version": 2,
        "examples": 4,
        "run_id": "test-run",
        "dataset": "test/dataset",
    }

    values = {
        "base": [True, True, False, False],
        "sft": [True, True, True, False],
        "dpo": [True, True, True, False],
    }

    for name, correct in values.items():
        report[name] = {
            "preference_accuracy": sum(correct) / len(correct),
            "per_example": make_rows(correct),
        }

    return report


def test_wilson_interval():
    lower, upper = wilson_interval(50, 100)

    assert lower == pytest.approx(0.4038, abs=0.001)
    assert upper == pytest.approx(0.5962, abs=0.001)


def test_invalid_wilson_count():
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_quantile():
    assert quantile([1, 2, 3, 4], 0.5) == 2.5


def test_mcnemar_identical_models():
    values = [True, False, True]

    result = mcnemar_exact(values, values)

    assert result["p_value"] == 1.0
    assert result["discordant"] == 0


def test_mcnemar_improvement():
    result = mcnemar_exact(
        [False] * 10,
        [True] * 10,
    )

    assert result["improved"] == 10
    assert result["worsened"] == 0
    assert result["p_value"] == pytest.approx(0.001953125)


def test_bootstrap_identical_models():
    values = [True, False, True]

    result = paired_bootstrap(
        values,
        values,
        iterations=100,
    )

    assert result["difference"] == 0
    assert result["ci_lower"] == 0
    assert result["ci_upper"] == 0


def test_bootstrap_reproducibility():
    first = [True, False, True]
    second = [True, True, False]

    assert paired_bootstrap(first, second, iterations=100) == paired_bootstrap(
        first, second, iterations=100
    )


def test_duplicate_indices():
    rows = make_rows([True, False])

    rows[1]["index"] = 0

    with pytest.raises(ValueError, match="Duplicate"):
        validate_rows(rows)


def test_nonfinite_margin():
    rows = make_rows([True])

    rows[0]["margin"] = float("nan")

    with pytest.raises(ValueError, match="Nonfinite"):
        validate_rows(rows)


def test_invalid_correctness():
    rows = make_rows([True])

    rows[0]["margin"] = -0.5

    with pytest.raises(ValueError, match="disagree"):
        validate_rows(rows)


def test_mismatched_pairs():
    first = make_rows([True, False])
    second = make_rows([True, False])

    second[1]["index"] = 2

    with pytest.raises(ValueError, match="indices"):
        compare_models(
            "base",
            "sft",
            first,
            second,
        )


def test_truncation_summary():
    rows = make_rows([True, False, True])

    rows[0]["truncated"] = False
    rows[1]["truncated"] = True
    rows[2]["truncated"] = False

    summary = summarize_model("base", rows)

    assert summary["truncation_rate"] == pytest.approx(1 / 3)
    assert summary["untruncated_accuracy"] == 1.0


def test_missing_truncation_information():
    summary = summarize_model(
        "base",
        make_rows([True, False]),
    )

    assert summary["truncation_rate"] is None


def test_holm_correction():
    comparisons = [
        {"p_value": 0.01},
        {"p_value": 0.04},
        {"p_value": 0.03},
    ]

    holm_adjust(comparisons)

    assert comparisons[0]["adjusted_p_value"] == pytest.approx(0.03)
    assert comparisons[1]["adjusted_p_value"] == pytest.approx(0.06)
    assert comparisons[2]["adjusted_p_value"] == pytest.approx(0.06)


def test_leaderboard_ranking():
    result = build_benchmark_report(
        make_report(),
        iterations=100,
    )

    rows = result["leaderboard"]

    assert rows[0]["model"] == "sft"
    assert rows[0]["rank"] == 1
    assert rows[1]["rank"] == 1
    assert rows[2]["rank"] == 3


def test_legacy_schema_support():
    result = build_benchmark_report(
        make_report(),
        iterations=100,
    )

    assert result["source_evaluation_schema"] == 2
    assert result["lineage_status"] == "not_recorded"


def test_schema_three_support():
    report = make_report()
    report["evaluation_schema_version"] = 3

    report["model_provenance"] = {
        "lineage": {
            "status": "verified",
        }
    }

    result = build_benchmark_report(
        report,
        iterations=100,
    )

    assert result["source_evaluation_schema"] == 3
    assert result["lineage_status"] == "verified"


def test_reject_inconsistent_accuracy():
    report = make_report()

    report["base"]["preference_accuracy"] = 0.99

    with pytest.raises(ValueError, match="Accuracy mismatch"):
        build_benchmark_report(
            report,
            iterations=100,
        )
