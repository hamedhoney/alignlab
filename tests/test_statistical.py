import json
from copy import deepcopy

import pytest

from alignlab.evaluation.statistical import (
    analyze_statistics,
    discordant_pairs,
    exact_mcnemar,
    extract_correctness,
    holm_correction,
    paired_bootstrap,
    percentile,
    render_markdown,
    wilson_interval,
)


@pytest.fixture
def report():
    observations = {
        "base": [True, True, False, False, True],
        "sft": [True, True, True, False, True],
        "dpo": [True, True, True, True, True],
    }

    payload = {"examples": 5}

    for model, values in observations.items():
        payload[model] = {
            "preference_accuracy": sum(values) / len(values),
            "per_example": [
                {
                    "index": index,
                    "correct": value,
                }
                for index, value in enumerate(values)
            ],
        }

    return payload


def test_wilson_known_result():
    result = wilson_interval(50, 100)

    assert result["lower"] == pytest.approx(
        0.4038315,
        abs=1e-6,
    )

    assert result["upper"] == pytest.approx(
        0.5961685,
        abs=1e-6,
    )


def test_wilson_zero_successes():
    result = wilson_interval(0, 100)

    assert result["lower"] == pytest.approx(0)
    assert result["upper"] > 0


def test_wilson_all_successes():
    result = wilson_interval(100, 100)

    assert result["upper"] == pytest.approx(1)
    assert result["lower"] < 1


@pytest.mark.parametrize(
    ("correct", "total"),
    [
        (-1, 100),
        (101, 100),
        (0, 0),
        (1, -1),
        (True, 10),
    ],
)
def test_invalid_wilson_inputs(correct, total):
    with pytest.raises(ValueError):
        wilson_interval(correct, total)


def test_percentile():
    assert percentile([0, 1, 2, 3], 0.5) == 1.5


def test_percentile_endpoints():
    assert percentile([1, 2, 3], 0) == 1
    assert percentile([1, 2, 3], 1) == 3


def test_bootstrap_identical():
    values = [True, False, True, False]

    result = paired_bootstrap(
        values,
        values,
        iterations=200,
    )

    assert result["estimate"] == 0
    assert result["lower"] == 0
    assert result["upper"] == 0


def test_bootstrap_perfect_improvement():
    result = paired_bootstrap(
        [False] * 10,
        [True] * 10,
        iterations=200,
    )

    assert result["estimate"] == 1
    assert result["lower"] == 1
    assert result["upper"] == 1


def test_bootstrap_deterministic():
    first = [True, False, False, True]
    second = [True, True, False, True]

    a = paired_bootstrap(first, second, iterations=200)
    b = paired_bootstrap(first, second, iterations=200)

    assert a == b


def test_bootstrap_direction():
    first = [True, False, False, True]
    second = [True, True, False, True]

    result = paired_bootstrap(
        first,
        second,
        iterations=200,
    )

    assert result["estimate"] == 0.25


def test_bootstrap_invalid_iterations():
    with pytest.raises(ValueError, match="100"):
        paired_bootstrap(
            [True],
            [False],
            iterations=10,
        )


def test_invalid_paired_lengths():
    with pytest.raises(ValueError, match="sample sizes"):
        paired_bootstrap(
            [True],
            [False, True],
        )


def test_discordant_pairs():
    result = discordant_pairs(
        [True, True, False, False],
        [True, False, True, False],
    )

    assert result == {
        "both_correct": 1,
        "first_only": 1,
        "second_only": 1,
        "both_incorrect": 1,
    }


def test_mcnemar_no_discordance():
    result = exact_mcnemar(
        [True, False],
        [True, False],
    )

    assert result["p_value"] == 1
    assert result["discordant_count"] == 0


def test_mcnemar_balanced():
    result = exact_mcnemar(
        [True, False],
        [False, True],
    )

    assert result["p_value"] == 1


def test_mcnemar_known_result():
    result = exact_mcnemar(
        [False] * 10,
        [True] * 10,
    )

    assert result["p_value"] == pytest.approx(2 / 1024)


def test_mcnemar_symmetric():
    first = [True, False, False, True]
    second = [True, True, True, True]

    assert exact_mcnemar(first, second)["p_value"] == exact_mcnemar(second, first)["p_value"]


def test_holm_known_result():
    result = holm_correction(
        {
            "a": 0.01,
            "b": 0.03,
            "c": 0.04,
        }
    )

    assert result["a"]["adjusted_p_value"] == pytest.approx(0.03)
    assert result["b"]["adjusted_p_value"] == pytest.approx(0.06)
    assert result["c"]["adjusted_p_value"] == pytest.approx(0.06)

    assert result["a"]["significant"] is True
    assert result["b"]["significant"] is False
    assert result["c"]["significant"] is False


def test_holm_monotonic():
    result = holm_correction(
        {
            "a": 0.01,
            "b": 0.011,
            "c": 0.012,
        }
    )

    assert (
        result["a"]["adjusted_p_value"]
        <= result["b"]["adjusted_p_value"]
        <= result["c"]["adjusted_p_value"]
    )


def test_holm_invalid_pvalue():
    with pytest.raises(ValueError, match="p-value"):
        holm_correction({"a": 1.5})


def test_holm_empty():
    with pytest.raises(ValueError, match="No p-values"):
        holm_correction({})


def test_extract_correctness(report):
    result = extract_correctness(
        report,
        require_clean=False,
    )

    assert sum(result["base"]) == 3
    assert sum(result["sft"]) == 4
    assert sum(result["dpo"]) == 5


def test_clean_benchmark_required(report):
    with pytest.raises(ValueError, match="evaluation selection"):
        extract_correctness(report)


def test_wrong_example_count(report):
    report["examples"] = 10

    with pytest.raises(ValueError, match="count mismatch"):
        extract_correctness(
            report,
            require_clean=False,
        )


def test_wrong_accuracy(report):
    report["base"]["preference_accuracy"] = 0.99

    with pytest.raises(ValueError, match="Accuracy mismatch"):
        extract_correctness(
            report,
            require_clean=False,
        )


def test_wrong_index_order(report):
    report["base"]["per_example"].reverse()

    with pytest.raises(ValueError, match="ordering"):
        extract_correctness(
            report,
            require_clean=False,
        )


def test_nonboolean_correctness(report):
    report["base"]["per_example"][0]["correct"] = 1

    with pytest.raises(ValueError, match="boolean"):
        extract_correctness(
            report,
            require_clean=False,
        )


def test_full_analysis(report):
    result = analyze_statistics(
        report,
        iterations=200,
        require_clean=False,
    )

    assert result["passed"]
    assert result["examples"] == 5
    assert len(result["comparisons"]) == 3
    assert result["models"]["base"]["accuracy"] == 0.6


def test_accuracy_difference(report):
    result = analyze_statistics(
        report,
        iterations=200,
        require_clean=False,
    )

    comparison = result["comparisons"]["base_vs_dpo"]

    assert comparison["accuracy_difference_pp"] == pytest.approx(40)


def test_analysis_deterministic(report):
    first = analyze_statistics(
        report,
        iterations=200,
        require_clean=False,
    )

    second = analyze_statistics(
        report,
        iterations=200,
        require_clean=False,
    )

    assert first == second


def test_input_unchanged(report):
    original = deepcopy(report)

    analyze_statistics(
        report,
        iterations=200,
        require_clean=False,
    )

    assert report == original


def test_json_serialization(report):
    result = analyze_statistics(
        report,
        iterations=200,
        require_clean=False,
    )

    json.dumps(result, allow_nan=False)


def test_markdown(report):
    result = analyze_statistics(
        report,
        iterations=200,
        require_clean=False,
    )

    markdown = render_markdown(result)

    assert "Statistical Evaluation" in markdown
    assert "Discordant pairs" in markdown
    assert "60.00%" in markdown
    assert "Holm p" in markdown
