from copy import deepcopy

import pytest

from alignlab.evaluation.context_analysis import (
    build_context_comparison,
    context_length,
)


def make_report(length=512, accuracy=0.58):
    model = {
        "preference_accuracy": accuracy,
        "total_logprob_accuracy": 0.45,
        "mean_margin": 0.35,
        "evaluation_seconds": 100.0,
        "truncation": {
            "pair_rate": 0.4,
            "prompt_rate": 0.2,
            "chosen_rate": 0.25,
            "rejected_rate": 0.15,
            "untruncated_examples": 300,
            "untruncated_accuracy": 0.57,
        },
    }

    return {
        "evaluation_schema_version": 3,
        "benchmark_id": "ultrafeedback-clean-v1",
        "examples": 500,
        "max_length": length,
        "scoring": "shared-context",
        "scoring_protocol": {
            "shared_prompt_context": True,
        },
        "evaluation_selection": {
            "selection_fingerprint": "selection-hash",
        },
        "model_provenance": {
            "base_model_id": "Qwen/Qwen3-1.7B",
            "base_model_revision": "a" * 40,
            "sft": {
                "fingerprint": "sft-hash",
            },
            "dpo": {
                "fingerprint": "dpo-hash",
            },
        },
        "base": deepcopy(model),
        "sft": deepcopy(model),
        "dpo": deepcopy(model),
    }


def test_context_length():
    assert context_length(make_report(1024)) == 1024


def test_missing_context_length():
    report = make_report()
    del report["max_length"]

    with pytest.raises(ValueError, match="maximum"):
        context_length(report)


def test_compare_context_lengths():
    report = build_context_comparison(
        [
            make_report(512, 0.58),
            make_report(1024, 0.60),
        ]
    )

    assert report["context_lengths"] == [512, 1024]
    assert len(report["results"]) == 6

    for row in report["results"]:
        if row["max_length"] == 1024:
            assert row["accuracy_change_pp"] == pytest.approx(2.0)


def test_duplicate_context_length():
    with pytest.raises(ValueError, match="Duplicate"):
        build_context_comparison(
            [
                make_report(512),
                make_report(512),
            ]
        )


def test_changed_selection_rejected():
    first = make_report(512)
    second = make_report(1024)

    second["evaluation_selection"]["selection_fingerprint"] = "different-selection"

    with pytest.raises(ValueError, match="Incompatible"):
        build_context_comparison([first, second])


def test_changed_adapter_rejected():
    first = make_report(512)
    second = make_report(1024)

    second["model_provenance"]["dpo"]["fingerprint"] = "different-adapter"

    with pytest.raises(ValueError, match="Incompatible"):
        build_context_comparison([first, second])


def test_runtime_ratio():
    first = make_report(512)
    second = make_report(1024)

    second["base"]["evaluation_seconds"] = 150.0

    result = build_context_comparison([first, second])

    row = next(
        item for item in result["results"] if item["model"] == "base" and item["max_length"] == 1024
    )

    assert row["runtime_ratio"] == pytest.approx(1.5)


def test_truncation_reduction():
    first = make_report(512)
    second = make_report(1024)

    second["base"]["truncation"]["pair_rate"] = 0.1

    result = build_context_comparison([first, second])

    row = next(
        item for item in result["results"] if item["model"] == "base" and item["max_length"] == 1024
    )

    assert row["truncation_change_pp"] == pytest.approx(-30)


def test_single_report_rejected():
    with pytest.raises(ValueError, match="At least two"):
        build_context_comparison([make_report()])
