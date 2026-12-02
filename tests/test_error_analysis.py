import json
from copy import deepcopy

import pytest

from alignlab.evaluation.error_analysis import (
    analyze_errors,
    compare_model_errors,
    compare_scoring_methods,
    length_preference,
    length_stratification,
    pearson_correlation,
    render_markdown,
    summarize_group,
    truncation_analysis,
    validate_report,
    validate_row,
)


def make_row(
    index,
    chosen_tokens,
    rejected_tokens,
    correct,
    truncated=False,
):
    """Create a synthetic evaluation observation."""
    chosen = -1.0 if correct else -2.0
    rejected = -2.0 if correct else -1.0

    chosen_total = chosen * chosen_tokens
    rejected_total = rejected * rejected_tokens

    return {
        "index": index,
        "prompt_tokens": 100,
        "chosen_tokens": chosen_tokens,
        "rejected_tokens": rejected_tokens,
        "original_prompt_tokens": 100,
        "original_chosen_tokens": (chosen_tokens + 10 if truncated else chosen_tokens),
        "original_rejected_tokens": rejected_tokens,
        "prompt_truncated": False,
        "chosen_truncated": truncated,
        "rejected_truncated": False,
        "truncated": truncated,
        "chosen_logprob": chosen,
        "rejected_logprob": rejected,
        "chosen_total_logprob": chosen_total,
        "rejected_total_logprob": rejected_total,
        "margin": chosen - rejected,
        "total_margin": chosen_total - rejected_total,
        "correct": correct,
        "total_correct": chosen_total > rejected_total,
    }


@pytest.fixture
def report():
    lengths = [
        (10, 30),
        (30, 10),
        (20, 20),
        (15, 25),
        (40, 10),
    ]

    correctness = {
        "base": [True, False, True, False, False],
        "sft": [True, True, True, False, False],
        "dpo": [True, False, True, True, False],
    }

    payload = {
        "examples": 5,
        "evaluation_schema_version": 3,
    }

    for model, values in correctness.items():
        rows = [
            make_row(
                index,
                chosen,
                rejected,
                values[index],
                truncated=index == 3,
            )
            for index, (chosen, rejected) in enumerate(lengths)
        ]

        payload[model] = {
            "preference_accuracy": sum(values) / len(values),
            "per_example": rows,
        }

    return payload


def test_valid_row():
    row = make_row(0, 10, 20, True)

    validate_row(row)


def test_valid_report(report):
    assert validate_report(
        report,
        require_clean=False,
    )


def test_empty_group():
    result = summarize_group([])

    assert result["examples"] == 0
    assert result["accuracy"] is None


def test_group_accuracy(report):
    result = summarize_group(report["base"]["per_example"])

    assert result["accuracy"] == 0.4
    assert result["correct"] == 2


def test_length_groups(report):
    groups = length_stratification(report["base"]["per_example"])

    assert groups["chosen_shorter"]["examples"] == 2
    assert groups["chosen_longer"]["examples"] == 2
    assert groups["equal_length"]["examples"] == 1


def test_shorter_preference():
    rows = [
        make_row(0, 10, 30, True),
        make_row(1, 30, 10, False),
    ]

    result = length_preference(rows)

    assert result["shorter_selection_rate"] == 1.0


def test_longer_preference():
    rows = [
        make_row(0, 10, 30, False),
        make_row(1, 30, 10, True),
    ]

    result = length_preference(rows)

    assert result["longer_selection_rate"] == 1.0


def test_equal_length_excluded():
    rows = [
        make_row(0, 10, 10, True),
    ]

    result = length_preference(rows)

    assert result["equal_length"] == 1
    assert result["shorter_selection_rate"] is None


def test_score_ties_excluded():
    row = make_row(0, 10, 20, True)
    row["margin"] = 0.0

    result = length_preference([row])

    assert result["score_ties"] == 1
    assert result["shorter_selection_rate"] is None


def test_positive_correlation():
    result = pearson_correlation(
        [1, 2, 3],
        [2, 4, 6],
    )

    assert result == pytest.approx(1.0)


def test_negative_correlation():
    result = pearson_correlation(
        [1, 2, 3],
        [6, 4, 2],
    )

    assert result == pytest.approx(-1.0)


def test_constant_correlation():
    assert (
        pearson_correlation(
            [1, 1, 1],
            [1, 2, 3],
        )
        is None
    )


def test_truncation_analysis(report):
    result = truncation_analysis(report["base"]["per_example"])

    assert result["truncation_rate"] == 0.2
    assert result["truncated"]["examples"] == 1
    assert result["untruncated"]["examples"] == 4


def test_no_truncation():
    rows = [
        make_row(0, 10, 20, True),
    ]

    result = truncation_analysis(rows)

    assert result["truncation_rate"] == 0
    assert result["truncated"]["accuracy"] is None
    assert result["accuracy_difference_pp"] is None


def test_scoring_disagreement():
    rows = [
        make_row(0, 30, 10, True),
    ]

    result = compare_scoring_methods(rows)

    assert result["mean_token_accuracy"] == 1
    assert result["total_logprob_accuracy"] == 0
    assert result["disagreement_count"] == 1


def test_improvement_detection(report):
    result = compare_model_errors(
        report["base"]["per_example"],
        report["sft"]["per_example"],
    )

    assert result["improvement_indices"] == [1]
    assert result["regression_count"] == 0
    assert result["net_accuracy_change_pp"] == 20


def test_regression_detection(report):
    result = compare_model_errors(
        report["sft"]["per_example"],
        report["dpo"]["per_example"],
    )

    assert result["improvement_indices"] == [3]
    assert result["regression_indices"] == [1]
    assert result["net_improvements"] == 0


def test_shared_errors(report):
    result = analyze_errors(
        report,
        require_clean=False,
    )

    shared = result["shared_errors"]

    assert shared["all_correct_count"] == 2
    assert shared["all_incorrect_count"] == 1
    assert shared["hardest_examples"][0]["index"] == 4


def test_invalid_token_count():
    row = make_row(0, 10, 20, True)
    row["chosen_tokens"] = 0

    with pytest.raises(ValueError, match="token count"):
        validate_row(row)


def test_invalid_truncation_flag():
    row = make_row(0, 10, 20, True)
    row["truncated"] = True

    with pytest.raises(ValueError, match="truncation"):
        validate_row(row)


def test_nonfinite_margin():
    row = make_row(0, 10, 20, True)
    row["margin"] = float("nan")

    with pytest.raises(ValueError, match="Nonfinite"):
        validate_row(row)


def test_wrong_margin():
    row = make_row(0, 10, 20, True)
    row["margin"] = 5.0

    with pytest.raises(ValueError, match="margin"):
        validate_row(row)


def test_wrong_correctness():
    row = make_row(0, 10, 20, True)
    row["correct"] = False

    with pytest.raises(ValueError, match="correctness"):
        validate_row(row)


def test_wrong_schema(report):
    report["evaluation_schema_version"] = 2

    with pytest.raises(ValueError, match="schema version"):
        validate_report(
            report,
            require_clean=False,
        )


def test_context_mismatch(report):
    row = report["sft"]["per_example"][0]

    row["prompt_tokens"] = 110
    row["original_prompt_tokens"] = 110

    with pytest.raises(ValueError, match="Shared context"):
        validate_report(
            report,
            require_clean=False,
        )


def test_pattern_counts(report):
    result = analyze_errors(
        report,
        require_clean=False,
    )

    patterns = result["shared_errors"]["patterns"]

    assert sum(pattern["count"] for pattern in patterns.values()) == report["examples"]


def test_json_serialization(report):
    result = analyze_errors(
        report,
        require_clean=False,
    )

    json.dumps(result, allow_nan=False)


def test_inputs_unchanged(report):
    original = deepcopy(report)

    analyze_errors(
        report,
        require_clean=False,
    )

    assert report == original


def test_markdown(report):
    result = analyze_errors(
        report,
        require_clean=False,
    )

    markdown = render_markdown(result)

    assert "Preference Error Analysis" in markdown
    assert "Response-length preference" in markdown
    assert "Truncation sensitivity" in markdown
    assert "Model improvements and regressions" in markdown
