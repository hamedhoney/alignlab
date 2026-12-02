import json

import pytest

from alignlab.experiment_tracker import (
    classify_report,
    comparison_rows,
    discover_experiments,
    experiment_status,
    extract_metrics,
    filter_experiments,
    fingerprint,
    index_report,
    is_synthetic,
    load_indexed_report,
    summarize_experiments,
)


def write_json(path, payload):
    """Write a test artifact."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


@pytest.fixture
def payload():
    return {
        "schema_version": 1,
        "experiment_type": "frozen_dpo_hyperparameter_trial",
        "run_id": "dpo-sft-pilot-baseline-test",
        "parent_id": "sft-pilot",
        "trial_id": "baseline",
        "configuration": {
            "learning_rate": 5e-6,
            "beta": 0.1,
            "training_examples": 2000,
            "validation_examples": 200,
        },
        "dataset_selection": {
            "selection_fingerprint": "a" * 64,
        },
        "gpu_submitted": False,
    }


@pytest.fixture
def records(tmp_path, payload):
    write_json(
        tmp_path / "baseline" / "experiment.json",
        payload,
    )

    second = {
        **payload,
        "run_id": "dpo-sft-pilot-lr-medium-test",
        "trial_id": "lr-medium",
    }

    write_json(
        tmp_path / "lr-medium" / "experiment.json",
        second,
    )

    return discover_experiments(tmp_path)["records"]


def test_classification(payload):
    assert classify_report(payload, "experiment.json") == "frozen_dpo_hyperparameter_trial"


def test_unknown_report():
    assert (
        classify_report(
            {"unknown": True},
            "unknown.json",
        )
        is None
    )


def test_three_way_classification():
    payload = {
        "base": {},
        "sft": {},
        "dpo": {},
    }

    assert (
        classify_report(
            payload,
            "three_way_comparison.json",
        )
        == "three_way_evaluation"
    )


def test_staged_status(payload):
    assert (
        experiment_status(
            payload,
            payload["experiment_type"],
        )
        == "staged"
    )


def test_failed_status(payload):
    payload["passed"] = False

    assert (
        experiment_status(
            payload,
            payload["experiment_type"],
        )
        == "failed"
    )


def test_submission_status():
    assert (
        experiment_status(
            {"gpu_submitted": True},
            "frozen_dpo_submission",
        )
        == "submitted"
    )


def test_runtime_verified_status():
    assert (
        experiment_status(
            {"runtime_verified": True},
            "frozen_dpo_submission",
        )
        == "runtime_verified"
    )


def test_configured_sft_status():
    assert (
        experiment_status(
            {},
            "profiled_sft_training",
        )
        == "configured"
    )


def test_incomplete_dpo_status():
    payload = {
        "passed": True,
        "global_step": 199,
        "expected_steps": 200,
    }

    assert (
        experiment_status(
            payload,
            "dpo_hyperparameter_trial",
        )
        == "configured"
    )


def test_completed_dpo_status():
    payload = {
        "passed": True,
        "global_step": 200,
        "expected_steps": 200,
    }

    assert (
        experiment_status(
            payload,
            "dpo_hyperparameter_trial",
        )
        == "completed"
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"synthetic": True},
        {"simulated": True},
        {"run_id": "synthetic-test"},
        {"experiment_id": "fixture-example"},
    ],
)
def test_synthetic_detection(payload):
    assert is_synthetic(payload)


def test_extract_metrics(payload):
    metrics = extract_metrics(
        payload,
        payload["experiment_type"],
    )

    assert metrics["Training examples"] == 2000
    assert metrics["Validation examples"] == 200
    assert metrics["Learning rate"] == 5e-6


def test_nonfinite_metrics_excluded(payload):
    payload["configuration"]["beta"] = float("nan")

    metrics = extract_metrics(
        payload,
        payload["experiment_type"],
    )

    assert "Beta" not in metrics


def test_index_report(tmp_path, payload):
    path = tmp_path / "experiment.json"

    write_json(path, payload)

    record = index_report(path, tmp_path)

    assert record["parent"] == "sft-pilot"
    assert record["trial"] == "baseline"
    assert record["status"] == "staged"
    assert record["sha256"] == fingerprint(path)


def test_discovery(records):
    assert len(records) == 2


def test_empty_directory(tmp_path):
    result = discover_experiments(tmp_path)

    assert result["records"] == []


def test_missing_directory(tmp_path):
    result = discover_experiments(tmp_path / "missing")

    assert result["records"] == []


def test_invalid_json(tmp_path):
    path = tmp_path / "invalid.json"

    path.write_text(
        "invalid",
        encoding="utf-8",
    )

    result = discover_experiments(tmp_path)

    assert len(result["errors"]) == 1


def test_synthetic_excluded(tmp_path, payload):
    payload["run_id"] = "synthetic-example"

    write_json(
        tmp_path / "experiment.json",
        payload,
    )

    assert not discover_experiments(tmp_path)["records"]


def test_search(records):
    result = filter_experiments(
        records,
        query="baseline",
    )

    assert len(result) == 1
    assert result[0]["trial"] == "baseline"


def test_case_insensitive_search(records):
    result = filter_experiments(
        records,
        query="SFT-PILOT",
    )

    assert len(result) == 2


def test_category_filter(records):
    assert (
        len(
            filter_experiments(
                records,
                categories=["DPO Staging"],
            )
        )
        == 2
    )


def test_status_filter(records):
    assert not filter_experiments(
        records,
        statuses=["completed"],
    )


def test_parent_filter(records):
    assert not filter_experiments(
        records,
        parents=["sft-research"],
    )


def test_summary(records):
    result = summarize_experiments(records)

    assert result["artifacts"] == 2
    assert result["distinct_run_ids"] == 2
    assert result["statuses"]["staged"] == 2


def test_comparison(records):
    rows = comparison_rows(records)

    assert rows
    assert any(row["Field"] == "Learning rate" for row in rows)


def test_empty_comparison():
    assert comparison_rows([]) == []


def test_reload_artifact(tmp_path, payload):
    path = tmp_path / "experiment.json"

    write_json(path, payload)

    record = index_report(path, tmp_path)

    assert load_indexed_report(record, tmp_path) == payload


def test_modified_artifact_rejected(tmp_path, payload):
    path = tmp_path / "experiment.json"

    write_json(path, payload)

    record = index_report(path, tmp_path)

    payload["trial_id"] = "modified"

    write_json(path, payload)

    with pytest.raises(
        ValueError,
        match="changed since indexing",
    ):
        load_indexed_report(record, tmp_path)


def test_verified_inventory(tmp_path, payload):
    path = tmp_path / "experiment.json"

    write_json(path, payload)

    write_json(
        tmp_path / "artifact_inventory.json",
        {
            "experiment.json": fingerprint(path),
        },
    )

    record = index_report(path, tmp_path)

    assert record["integrity"] == "verified"


def test_unlisted_artifact(tmp_path, payload):
    path = tmp_path / "experiment.json"
    other = tmp_path / "other.json"

    write_json(path, payload)
    write_json(other, {})

    write_json(
        tmp_path / "artifact_inventory.json",
        {
            "other.json": fingerprint(other),
        },
    )

    record = index_report(path, tmp_path)

    assert record["integrity"] == "not_listed"


def test_failed_inventory(tmp_path, payload):
    path = tmp_path / "experiment.json"

    write_json(path, payload)

    write_json(
        tmp_path / "artifact_inventory.json",
        {
            "experiment.json": "a" * 64,
        },
    )

    record = index_report(path, tmp_path)

    assert record["integrity"] == "failed"


def test_json_serialization(records):
    json.dumps(records, allow_nan=False)
