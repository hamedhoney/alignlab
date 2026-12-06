import ast
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from alignlab.evaluation.dpo_sweep import DPOSweep
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))

from stage_dpo_experiment import (  # noqa: E402
    configure_trainer,
    render_experiment,
    render_parent_resolver,
    replace_source_resolver,
    resolve_distribution,
    stage_notebook,
    validate_staged_notebook,
)


@pytest.fixture
def sweep():
    return DPOSweep.load(ROOT / "configs/dpo-sweep.json")


@pytest.fixture
def registry():
    return ModelRegistry.load(ROOT / "configs/model-registry.json")


@pytest.fixture
def notebook():
    path = ROOT / "notebooks/03_dpo_training.ipynb"

    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def resolver_source():
    path = ROOT / "src/alignlab/adapter_resolver.py"

    return path.read_text(encoding="utf-8")


@pytest.fixture
def pilot(registry):
    return resolve_distribution(registry, "sft-pilot")


def test_resolve_pilot(pilot):
    parent, inventory = pilot

    assert parent["experiment_id"] == "sft-ea842af59411"
    assert parent["training_examples"] == 2000
    assert len(inventory) == 15


def test_unverified_parent_rejected(registry):
    payload = deepcopy(registry.payload)

    payload["models"]["sft-research"]["status"] = "training"
    payload["models"]["sft-research"]["distribution_verified"] = False

    # Remove descendants from the synthetic pending registry.
    descendants = {"sft-research"}

    while True:
        discovered = {
            model_id
            for model_id, model in payload["models"].items()
            if model.get("parent") in descendants
        }

        if discovered.issubset(descendants):
            break

        descendants.update(discovered)

    for model_id in descendants - {"sft-research"}:
        del payload["models"][model_id]

    pending = ModelRegistry(payload)

    with pytest.raises(ValueError):
        resolve_distribution(pending, "sft-research")


def test_undistributed_parent_rejected(registry):
    payload = deepcopy(registry.payload)

    payload["models"]["sft-pilot"]["distribution_verified"] = False

    pending = ModelRegistry(payload)

    with pytest.raises(ValueError, match="distribution"):
        resolve_distribution(pending, "sft-pilot")


def test_replace_source_resolver():
    source = """
def resolve_sft_adapter():
    return "old-adapter", None


SFT_SOURCE, HF_READ_TOKEN = resolve_sft_adapter()
"""

    updated = replace_source_resolver(source)

    assert "old-adapter" not in updated
    assert "EXPECTED_KAGGLE_DATASET" in updated
    assert "SFT_SOURCE, HF_READ_TOKEN" in updated

    ast.parse(updated)


def test_missing_source_resolver():
    with pytest.raises(RuntimeError, match="one SFT source"):
        replace_source_resolver("x = 1")


@pytest.mark.parametrize(
    "trial_id",
    [
        "baseline",
        "lr-medium",
        "lr-high",
        "beta-low",
        "beta-medium",
        "beta-high",
    ],
)
def test_trainer_configuration(sweep, trial_id):
    config = sweep.get_trial(trial_id)

    source = """
args = DPOConfig(
    output_dir="checkpoints",
    beta=0.1,
    learning_rate=5e-6,
    max_steps=20,
)
"""

    updated = configure_trainer(source, config)

    tree = ast.parse(updated)

    call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "DPOConfig"
    )

    arguments = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}

    assert arguments["learning_rate"] == config["learning_rate"]
    assert arguments["beta"] == config["beta"]
    assert arguments["max_steps"] == 200
    assert arguments["gradient_accumulation_steps"] == 4
    assert arguments["fp16"] is True
    assert arguments["bf16"] is False
    assert arguments["max_grad_norm"] == 1.0


def test_render_experiment(sweep, pilot):
    parent, _ = pilot

    source = render_experiment(
        "baseline",
        sweep.get_trial("baseline"),
        parent,
        "a" * 64,
    )

    ast.parse(source)

    assert "EXPECTED_KAGGLE_DATASET" in source
    assert "DPO_TRIAL_CONFIG" in source


def test_render_parent_resolver(pilot, resolver_source):
    parent, inventory = pilot

    source = render_parent_resolver(
        parent,
        inventory,
        resolver_source,
    )

    ast.parse(source)

    assert "# ALIGNLAB_VERIFIED_SFT_RESOLVER_V1" in source
    assert "EXPECTED_SFT_PARENT" in source
    assert "EXPECTED_SFT_INVENTORY" in source


def stage_pilot(
    notebook,
    sweep,
    pilot,
    resolver_source,
    trial_id="baseline",
):
    parent, inventory = pilot

    return stage_notebook(
        notebook=notebook,
        trial_id=trial_id,
        config=sweep.get_trial(trial_id),
        parent=parent,
        inventory=inventory,
        resolver_source=resolver_source,
        run_id=f"dpo-pilot-{trial_id}-12345-1",
    )


def test_stage_actual_notebook(
    notebook,
    sweep,
    pilot,
    resolver_source,
):
    staged, fingerprint = stage_pilot(
        notebook,
        sweep,
        pilot,
        resolver_source,
    )

    assert len(fingerprint) == 64

    validate_staged_notebook(staged)


def test_original_notebook_unchanged(
    notebook,
    sweep,
    pilot,
    resolver_source,
):
    original = deepcopy(notebook)

    stage_pilot(
        notebook,
        sweep,
        pilot,
        resolver_source,
    )

    assert notebook == original


def test_unique_cell_ids(
    notebook,
    sweep,
    pilot,
    resolver_source,
):
    staged, _ = stage_pilot(
        notebook,
        sweep,
        pilot,
        resolver_source,
    )

    ids = [cell["id"] for cell in staged["cells"]]

    assert len(ids) == len(set(ids))


def test_outputs_cleared(
    notebook,
    sweep,
    pilot,
    resolver_source,
):
    staged, _ = stage_pilot(
        notebook,
        sweep,
        pilot,
        resolver_source,
    )

    for cell in staged["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_fingerprint_deterministic(
    notebook,
    sweep,
    pilot,
    resolver_source,
):
    _, first = stage_pilot(
        notebook,
        sweep,
        pilot,
        resolver_source,
    )

    _, second = stage_pilot(
        notebook,
        sweep,
        pilot,
        resolver_source,
    )

    assert first == second


def test_trial_changes_fingerprint(
    notebook,
    sweep,
    pilot,
    resolver_source,
):
    _, first = stage_pilot(
        notebook,
        sweep,
        pilot,
        resolver_source,
        "baseline",
    )

    _, second = stage_pilot(
        notebook,
        sweep,
        pilot,
        resolver_source,
        "beta-high",
    )

    assert first != second


def test_preflight_order(
    notebook,
    sweep,
    pilot,
    resolver_source,
):
    staged, _ = stage_pilot(
        notebook,
        sweep,
        pilot,
        resolver_source,
    )

    source = "\n".join(
        "".join(cell["source"]) for cell in staged["cells"] if cell["cell_type"] == "code"
    )

    assert source.index("dpo_preflight = {") < source.index("trainer.train()")

    assert source.index("trainer.train()") < source.index("dpo_experiment_report = {")
