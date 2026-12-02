import json

import pytest

from alignlab.dashboard import (
    context_rows,
    discover_reports,
    evaluation_rows,
    load_json,
    registry_rows,
    resolve_lineage,
    sha256_file,
    statistical_rows,
    summarize_selection,
    verify_inventory,
)


def write_json(path, payload):
    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


@pytest.fixture
def models():
    return {
        "qwen3-base": {
            "method": "base",
            "status": "pinned",
            "parent": None,
        },
        "sft-pilot": {
            "method": "sft",
            "status": "verified",
            "parent": "qwen3-base",
            "training_examples": 2000,
        },
        "dpo-pilot": {
            "method": "dpo",
            "status": "runtime_validated",
            "parent": "sft-pilot",
        },
    }


def test_load_json(tmp_path):
    path = tmp_path / "test.json"

    write_json(path, {"passed": True})

    assert load_json(path)["passed"]


def test_invalid_json_type(tmp_path):
    path = tmp_path / "test.json"

    write_json(path, [1, 2, 3])

    with pytest.raises(ValueError):
        load_json(path)


def test_registry_rows(models):
    rows = registry_rows(models)

    assert len(rows) == 3


def test_lineage(models):
    assert resolve_lineage(
        models,
        "dpo-pilot",
    ) == [
        "qwen3-base",
        "sft-pilot",
        "dpo-pilot",
    ]


def test_lineage_cycle(models):
    models["qwen3-base"]["parent"] = "dpo-pilot"

    with pytest.raises(ValueError, match="cycle"):
        resolve_lineage(models, "dpo-pilot")


def test_unknown_model(models):
    with pytest.raises(ValueError, match="Unknown"):
        resolve_lineage(models, "missing")


def test_missing_inventory(tmp_path):
    result = verify_inventory(tmp_path)

    assert result["status"] == "unavailable"
    assert not result["passed"]


def test_valid_inventory(tmp_path):
    artifact = tmp_path / "report.json"

    write_json(artifact, {"passed": True})

    write_json(
        tmp_path / "artifact_inventory.json",
        {
            "report.json": sha256_file(artifact),
        },
    )

    result = verify_inventory(tmp_path)

    assert result["passed"]


def test_modified_artifact(tmp_path):
    artifact = tmp_path / "report.json"

    write_json(artifact, {"passed": True})

    write_json(
        tmp_path / "artifact_inventory.json",
        {
            "report.json": sha256_file(artifact),
        },
    )

    write_json(artifact, {"passed": False})

    assert not verify_inventory(tmp_path)["passed"]


def test_empty_inventory(tmp_path):
    write_json(
        tmp_path / "artifact_inventory.json",
        {},
    )

    assert not verify_inventory(tmp_path)["passed"]


def test_unsafe_inventory(tmp_path):
    write_json(
        tmp_path / "artifact_inventory.json",
        {
            "../unsafe.json": "a" * 64,
        },
    )

    assert not verify_inventory(tmp_path)["passed"]


def test_discover_reports(tmp_path):
    write_json(
        tmp_path / "report.json",
        {
            "experiment_type": "test",
            "run_id": "real-run",
        },
    )

    reports = discover_reports(
        "report.json",
        "test",
        root=tmp_path,
    )

    assert len(reports) == 1


def test_synthetic_excluded(tmp_path):
    write_json(
        tmp_path / "report.json",
        {
            "experiment_type": "test",
            "run_id": "synthetic-example",
        },
    )

    assert not discover_reports(
        "report.json",
        "test",
        root=tmp_path,
    )


def test_invalid_report_skipped(tmp_path):
    path = tmp_path / "report.json"

    path.write_text(
        "invalid JSON",
        encoding="utf-8",
    )

    assert not discover_reports(
        "report.json",
        root=tmp_path,
    )


def test_evaluation_rows():
    report = {
        model: {
            "preference_accuracy": 0.6,
            "mean_margin": 0.2,
        }
        for model in ("base", "sft", "dpo")
    }

    rows = evaluation_rows(report)

    assert len(rows) == 3
    assert rows[0]["Model"] == "BASE"
    assert rows[0]["Preference accuracy"] == 0.6


def test_statistical_rows():
    report = {
        "comparisons": {
            "base_vs_sft": {
                "accuracy_difference_pp": 1.5,
                "paired_confidence_interval": {
                    "lower": -0.02,
                    "upper": 0.05,
                },
                "raw_p_value": 0.3,
                "adjusted_p_value": 0.9,
                "significant": False,
            },
        },
    }

    rows = statistical_rows(report)

    assert rows[0]["Lower CI (pp)"] == -2
    assert rows[0]["Upper CI (pp)"] == 5


def test_context_rows():
    report = {
        "experiment_type": "context_length_sensitivity",
        "results": [
            {
                "model": "base",
                "max_length": 512,
                "accuracy": 0.584,
                "total_logprob_accuracy": 0.454,
                "truncation_rate": 0.402,
                "evaluation_seconds": 123.0,
                "pairs_per_second": 4.0,
            },
        ],
    }

    rows = context_rows(report)

    assert rows[0]["Context length"] == 512
    assert rows[0]["Accuracy"] == 0.584


def test_selection_summary():
    selection = {
        "parent": {
            "model_id": "sft-pilot",
        },
        "training": {
            "selected_count": 2000,
        },
        "validation": {
            "selected_count": 200,
        },
        "selection_fingerprint": "a" * 64,
        "audits": [
            {
                "passed": True,
                "overlap_count": 0,
            },
        ],
        "passed": True,
    }

    result = summarize_selection(selection)

    assert result["passed"]
    assert result["passed_audits"] == 1
    assert result["training_examples"] == 2000
