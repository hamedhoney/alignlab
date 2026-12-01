from copy import deepcopy

import pytest

from alignlab.evaluation.paired_analysis import (
    align_rows,
    average_ranks,
    build_paired_analysis,
    compare_predictions,
    pearson_correlation,
    prediction_transitions,
    spearman_correlation,
    truncation_subgroups,
)


def make_rows(correct, truncated=None):
    if truncated is None:
        truncated = [False] * len(correct)

    return [
        {
            "index": index,
            "correct": value,
            "margin": 0.5 if value else -0.5,
            "truncated": truncated[index],
        }
        for index, value in enumerate(correct)
    ]


def make_report(length):
    rows = make_rows([True, True, False, False])

    model = {
        "preference_accuracy": 0.5,
        "per_example": rows,
    }

    return {
        "evaluation_schema_version": 3,
        "benchmark_id": "ultrafeedback-clean-v1",
        "examples": 4,
        "max_length": length,
        "scoring": "shared-context",
        "scoring_protocol": {
            "shared_prompt_context": True,
        },
        "evaluation_selection": {
            "selection_fingerprint": "test-selection",
        },
        "model_provenance": {
            "base_model_id": "Qwen/Qwen3-1.7B",
            "base_model_revision": "a" * 40,
            "sft": {"fingerprint": "sft-hash"},
            "dpo": {"fingerprint": "dpo-hash"},
        },
        "base": deepcopy(model),
        "sft": deepcopy(model),
        "dpo": deepcopy(model),
    }


def test_positive_pearson():
    assert pearson_correlation(
        [1, 2, 3],
        [2, 4, 6],
    ) == pytest.approx(1.0)


def test_negative_pearson():
    assert pearson_correlation(
        [1, 2, 3],
        [3, 2, 1],
    ) == pytest.approx(-1.0)


def test_constant_correlation():
    assert (
        pearson_correlation(
            [1, 1, 1],
            [1, 2, 3],
        )
        is None
    )


def test_nonfinite_correlation():
    with pytest.raises(ValueError, match="Nonfinite"):
        pearson_correlation(
            [1, float("nan")],
            [1, 2],
        )


def test_average_ranks():
    assert average_ranks([10, 20, 20, 40]) == [1.0, 2.5, 2.5, 4.0]


def test_spearman_monotonic():
    assert spearman_correlation(
        [1, 2, 3],
        [10, 20, 100],
    ) == pytest.approx(1.0)


def test_prediction_transitions():
    result = prediction_transitions(
        [True, True, False, False],
        [True, False, True, False],
    )

    assert result["both_correct"] == 1
    assert result["both_incorrect"] == 1
    assert result["improved"] == 1
    assert result["worsened"] == 1
    assert result["flip_rate"] == 0.5


def test_identical_predictions():
    rows = make_rows([True, False, True])

    result = compare_predictions(
        rows,
        rows,
        iterations=100,
    )

    assert result["accuracy_difference"] == 0
    assert result["p_value"] == 1
    assert result["transitions"]["flip_rate"] == 0


def test_improved_predictions():
    first = make_rows([False] * 10)
    second = make_rows([True] * 10)

    result = compare_predictions(
        first,
        second,
        iterations=100,
    )

    assert result["accuracy_difference"] == 1
    assert result["transitions"]["improved"] == 10
    assert result["p_value"] == pytest.approx(0.001953125)


def test_mismatched_indices():
    first = make_rows([True, False])
    second = make_rows([True, False])

    second[1]["index"] = 2

    with pytest.raises(ValueError, match="indices"):
        align_rows(first, second)


def test_truncation_subgroups():
    first = make_rows(
        [True, False, False, True],
        [False, True, True, False],
    )

    second = make_rows(
        [True, True, False, False],
        [False, False, True, True],
    )

    groups = truncation_subgroups(first, second)

    assert groups["never_truncated"]["examples"] == 1
    assert groups["truncation_resolved"]["examples"] == 1
    assert groups["still_truncated"]["examples"] == 1
    assert groups["newly_truncated"]["examples"] == 1

    assert groups["truncation_resolved"]["accuracy_difference"] == 1


def test_empty_subgroup():
    rows = make_rows([True, False])

    groups = truncation_subgroups(rows, rows)

    assert groups["truncation_resolved"]["examples"] == 0
    assert groups["truncation_resolved"]["candidate_accuracy"] is None


def test_full_paired_analysis():
    reports = [
        make_report(512),
        make_report(1024),
        make_report(2048),
    ]

    result = build_paired_analysis(
        reports,
        iterations=100,
    )

    assert len(result["context_comparisons"]) == 9
    assert len(result["final_model_comparisons"]) == 3
    assert result["final_context_length"] == 2048


def test_changed_identity():
    first = make_report(512)
    second = make_report(2048)

    second["evaluation_selection"]["selection_fingerprint"] = "different-selection"

    with pytest.raises(ValueError, match="Incompatible"):
        build_paired_analysis(
            [first, second],
            iterations=100,
        )


def test_duplicate_context():
    with pytest.raises(ValueError, match="Duplicate"):
        build_paired_analysis(
            [make_report(512), make_report(512)],
            iterations=100,
        )


def test_incomplete_evaluation():
    first = make_report(512)
    second = make_report(2048)

    second["base"]["per_example"].pop()

    with pytest.raises(ValueError, match="Incomplete"):
        build_paired_analysis(
            [first, second],
            iterations=100,
        )


def test_inconsistent_accuracy():
    first = make_report(512)
    second = make_report(2048)

    second["base"]["preference_accuracy"] = 0.9

    with pytest.raises(ValueError, match="Accuracy mismatch"):
        build_paired_analysis(
            [first, second],
            iterations=100,
        )
