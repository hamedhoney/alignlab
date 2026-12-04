"""Regression tests using the committed comparison and immutable sweep."""

import json
from pathlib import Path

import pytest

from alignlab.evaluation.dpo_profiles import build_plan
from alignlab.evaluation.dpo_sweep import DPOSweep

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inputs():
    profiles = json.loads((ROOT / "configs/dpo-profiles.json").read_text())
    comparison = json.loads(
        (ROOT / "results/dpo-comparison/sft-research/comparison.json").read_text()
    )
    return profiles, comparison, DPOSweep.load()


@pytest.mark.parametrize(
    ("profile", "steps", "new"),
    [
        ("extended", 500, False),
        ("research", 1250, True),
        ("full", 2500, True),
    ],
)
def test_profiles(inputs, profile, steps, new):
    plan = build_plan(*inputs, profile, "sft-research")
    assert plan["configuration"]["max_steps"] == steps
    assert plan["requires_new_selection"] is new
    assert plan["gpu_submitted"] is False
    assert inputs[2].get_trial("baseline")["max_steps"] == 200


def test_tampered_comparison(inputs):
    inputs[1]["selected_trial"] = "lr-high"
    with pytest.raises(ValueError, match="fingerprint"):
        build_plan(*inputs, "extended", "sft-research")


def test_wrong_parent(inputs):
    with pytest.raises(ValueError, match="Parent mismatch"):
        build_plan(*inputs, "extended", "sft-pilot")
