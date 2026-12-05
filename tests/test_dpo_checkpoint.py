"""CPU-only structural checkpoint tests."""

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "verify_dpo_checkpoint",
    Path(__file__).resolve().parents[1] / "scripts/verify_dpo_checkpoint.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def checkpoint(tmp_path):
    root = tmp_path / "checkpoint-50"
    root.mkdir()
    for name in (
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "scaler.pt",
        "adapter_model.safetensors",
        "adapter_config.json",
    ):
        (root / name).write_bytes(b"fixture")
    (root / "trainer_state.json").write_text(json.dumps({"global_step": 50}))
    return root


@pytest.fixture
def experiment():
    return {
        "run_id": "test",
        "experiment_fingerprint": "a" * 64,
        "plan_fingerprint": "b" * 64,
        "configuration": {"max_steps": 500},
    }


def test_inventory(checkpoint, experiment):
    assert MODULE.inventory_checkpoint(checkpoint, experiment)["global_step"] == 50


def test_missing_optimizer(checkpoint, experiment):
    (checkpoint / "optimizer.pt").unlink()
    with pytest.raises(ValueError, match="Missing checkpoint state"):
        MODULE.inventory_checkpoint(checkpoint, experiment)


def test_changed_bytes(checkpoint, experiment):
    before = MODULE.inventory_checkpoint(checkpoint, experiment)
    (checkpoint / "optimizer.pt").write_bytes(b"changed")
    assert MODULE.inventory_checkpoint(checkpoint, experiment) != before


def test_missing_scaler(checkpoint, experiment):
    (checkpoint / "scaler.pt").unlink()
    with pytest.raises(ValueError, match="scaler"):
        MODULE.inventory_checkpoint(checkpoint, experiment)
