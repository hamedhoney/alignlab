import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))

from stage_sft_training import (  # noqa: E402
    configure_trainer,
    is_magic_cell,
    load_profile,
    replace_assignments,
)


@pytest.mark.parametrize(
    ("name", "training", "validation", "steps"),
    [
        ("smoke", 100, 20, 13),
        ("pilot", 2000, 200, 250),
        ("research", 10000, 500, 1250),
        ("full", 50000, 1000, 6250),
    ],
)
def test_profiles(name, training, validation, steps):
    profile = load_profile(name)

    assert profile["training_examples"] == training
    assert profile["validation_examples"] == validation
    assert profile["estimated_steps"] == steps
    assert profile["initial_loss_scale"] == 128.0


def test_unknown_profile():
    with pytest.raises(ValueError, match="Unknown"):
        load_profile("invalid")


def test_invalid_dataset_size(tmp_path):
    source = ROOT / "configs/sft-training-profiles.json"
    config = json.loads(source.read_text(encoding="utf-8"))

    config["profiles"]["pilot"]["training_examples"] = 60000

    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="dataset size"):
        load_profile("pilot", path)


def test_invalid_loss_scale(tmp_path):
    source = ROOT / "configs/sft-training-profiles.json"
    config = json.loads(source.read_text(encoding="utf-8"))

    config["defaults"]["initial_loss_scale"] = 0

    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="loss scale"):
        load_profile("pilot", path)


def test_replace_assignments():
    source = "MAX_TRAIN_EXAMPLES = 100\nMAX_LENGTH = 512\nMODEL_ID = 'Qwen/Qwen3-1.7B'\n"

    updated, found = replace_assignments(
        source,
        {
            "MAX_TRAIN_EXAMPLES": 2000,
            "MAX_LENGTH": 1024,
        },
    )

    assert "MAX_TRAIN_EXAMPLES = 2000" in updated
    assert "MAX_LENGTH = 1024" in updated
    assert "MODEL_ID = 'Qwen/Qwen3-1.7B'" in updated

    assert found == {
        "MAX_TRAIN_EXAMPLES",
        "MAX_LENGTH",
    }

    ast.parse(updated)


def test_duplicate_assignment():
    source = "MAX_LENGTH = 512\nMAX_LENGTH = 256\n"

    with pytest.raises(RuntimeError, match="Duplicate"):
        replace_assignments(
            source,
            {"MAX_LENGTH": 1024},
        )


def test_configure_trainer():
    source = """
training_args = SFTConfig(
    output_dir="checkpoints",
    max_steps=30,
    learning_rate=2e-4,
    packing=False,
)
"""

    updated = configure_trainer(
        source,
        load_profile("pilot"),
    )

    tree = ast.parse(updated)

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "SFTConfig"
    ]

    assert len(calls) == 1

    arguments = {keyword.arg: ast.literal_eval(keyword.value) for keyword in calls[0].keywords}

    assert arguments["max_steps"] == -1
    assert arguments["num_train_epochs"] == 1
    assert arguments["gradient_accumulation_steps"] == 8
    assert arguments["fp16"] is True
    assert arguments["bf16"] is False
    assert arguments["packing"] is False
    assert arguments["eval_steps"] == 50
    assert arguments["save_steps"] == 50
    assert arguments["learning_rate"] == 1e-4
    assert arguments["max_grad_norm"] == 1.0
    assert arguments["logging_nan_inf_filter"] is False
    assert arguments["seed"] == 42
    assert arguments["data_seed"] == 42


@pytest.mark.parametrize(
    "source",
    [
        "%pip install torch",
        "!pip install torch",
        "%%bash\npip install torch",
        "# Install dependencies\n%pip install torch",
    ],
)
def test_magic_cells(source):
    assert is_magic_cell(source)


@pytest.mark.parametrize(
    "source",
    [
        "import torch",
        "MAX_LENGTH = 1024",
        "",
        "# Comment only",
    ],
)
def test_normal_python_cell(source):
    assert not is_magic_cell(source)
