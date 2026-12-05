"""Integration tests against the committed extended profile inputs."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage_dpo_experiment import save_json  # noqa: E402
from stage_dpo_profile import expected_artifacts  # noqa: E402
from validate_dpo_profile_submission import validate  # noqa: E402


@pytest.fixture
def staged(tmp_path):
    artifacts = expected_artifacts("dpo-sft-research-extended-test-1")
    for name, payload in artifacts.items():
        save_json(tmp_path / name, payload)
    return tmp_path, artifacts


def test_extended(staged):
    directory, artifacts = staged
    experiment = artifacts["experiment.json"]
    assert experiment["configuration"]["max_steps"] == 500
    assert experiment["selected_trial"] == "baseline"
    assert experiment["kernel_id"] == "hamedhani/alignlab-dpo-research-extended"
    assert artifacts["kernel-metadata.json"]["id"] == experiment["kernel_id"]
    assert validate(directory)["passed"]


@pytest.mark.parametrize(
    "name",
    [
        "plan.json",
        "experiment.json",
        "kernel-metadata.json",
        "frozen_selection.json",
        "03_dpo_frozen_experiment.ipynb",
    ],
)
def test_tampering(staged, name):
    directory, artifacts = staged
    artifacts[name]["unexpected"] = True
    save_json(directory / name, artifacts[name])
    with pytest.raises(ValueError, match="artifact mismatch"):
        validate(directory)
