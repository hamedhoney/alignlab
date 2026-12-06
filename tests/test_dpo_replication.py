"""Regression checks for isolated training seeds."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage_dpo_replication import SELECTION, expected, save_json, validate  # noqa: E402


def test_seeds():
    a = expected(123, "test-123")
    b = expected(456, "test-456")
    x, y = a["experiment.json"], b["experiment.json"]
    assert x["configuration"] == {**y["configuration"], "seed": 123}
    assert y["configuration"]["seed"] == 456
    assert x["configuration"]["max_steps"] == 200
    assert a["frozen_selection.json"] == b["frozen_selection.json"]
    assert a["frozen_selection.json"]["selection_fingerprint"] == SELECTION
    assert x["experiment_fingerprint"] != y["experiment_fingerprint"]
    assert x["kernel_id"] != y["kernel_id"]


def test_tampering(tmp_path):
    for name, payload in expected(123, "test").items():
        save_json(tmp_path / name, payload)
    assert validate(tmp_path, 123, "test")["passed"]
    save_json(tmp_path / "experiment.json", {})
    with pytest.raises(ValueError, match="artifact mismatch"):
        validate(tmp_path, 123, "test")


def test_invalid_seed():
    with pytest.raises(ValueError, match="Unsupported"):
        expected(42, "test")
