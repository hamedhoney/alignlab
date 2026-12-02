import ast
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from alignlab.evaluation.dpo_sweep import DPOSweep
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))

from frozen_dpo_dataset import (  # noqa: E402
    build_experiment_fingerprint,
    integrate_dataset,
    load_frozen_selection,
    render_assignment,
    render_runtime,
    require_disjoint,
    validate_frozen_notebook,
    verify_parent,
)
from stage_dpo_experiment import (  # noqa: E402
    REGISTRY,
    RESOLVER,
    SOURCE,
    SWEEP,
    load_json,
    resolve_distribution,
)
from stage_frozen_dpo_experiment import (  # noqa: E402
    stage_frozen,
)


@pytest.fixture
def parent():
    registry = ModelRegistry.load(REGISTRY)

    return resolve_distribution(
        registry,
        "sft-pilot",
    )


@pytest.fixture
def config():
    return DPOSweep.load(SWEEP).get_trial("baseline")


@pytest.fixture
def frozen(parent, config):
    identity, _ = parent

    return load_frozen_selection(
        "sft-pilot",
        identity,
        config,
    )


def test_frozen_selection(frozen):
    selection = frozen["selection"]

    assert selection["passed"]
    assert selection["training"]["selected_count"] == 2000
    assert selection["validation"]["selected_count"] == 200
    assert frozen["audit"]["passed"]
    assert frozen["audit"]["comparison_count"] == 10


def test_selection_fingerprint(frozen):
    fingerprint = frozen["selection"]["selection_fingerprint"]

    assert len(fingerprint) == 64


def test_wrong_parent_rejected(parent, frozen):
    identity, _ = parent

    with pytest.raises(ValueError, match="parent ID"):
        verify_parent(
            frozen["selection"],
            "sft-research",
            identity,
        )


def test_wrong_adapter_rejected(parent, frozen):
    identity, _ = parent

    changed = deepcopy(identity)
    changed["adapter_fingerprint"] = "a" * 64

    with pytest.raises(ValueError, match="parent mismatch"):
        verify_parent(
            frozen["selection"],
            "sft-pilot",
            changed,
        )


def test_wrong_dataset_size(parent, config):
    identity, _ = parent

    changed = deepcopy(config)
    changed["training_examples"] = 100

    with pytest.raises(ValueError, match="size mismatch"):
        load_frozen_selection(
            "sft-pilot",
            identity,
            changed,
        )


def test_wrong_seed(parent, config):
    identity, _ = parent

    changed = deepcopy(config)
    changed["seed"] = 123

    with pytest.raises(ValueError, match="seed mismatch"):
        load_frozen_selection(
            "sft-pilot",
            identity,
            changed,
        )


def test_overlap_rejected():
    with pytest.raises(ValueError, match="Contamination"):
        require_disjoint(
            {"a", "b"},
            {"b", "c"},
            "test_overlap",
        )


def test_disjoint_passes():
    require_disjoint(
        {"a"},
        {"b"},
        "test_disjoint",
    )


def test_json_assignment():
    source = render_assignment(
        "PAYLOAD",
        {
            "hash": "a" * 64,
            "values": list(range(100)),
        },
    )

    ast.parse(source)

    assert max(len(line) for line in source.splitlines()) <= 100


def test_runtime_code(frozen):
    source = render_runtime(frozen["selection"])

    ast.parse(source)

    assert "verify_frozen_rows" in source
    assert "convert_frozen_rows" in source
    assert "frozen_dataset_verification.json" in source


def test_experiment_fingerprint(parent, config, frozen):
    identity, inventory = parent

    first = build_experiment_fingerprint(
        identity,
        config,
        inventory,
        frozen["selection"],
    )

    second = build_experiment_fingerprint(
        identity,
        config,
        inventory,
        frozen["selection"],
    )

    assert first == second
    assert len(first) == 64


def test_selection_changes_identity(parent, config, frozen):
    identity, inventory = parent

    selection = deepcopy(frozen["selection"])

    first = build_experiment_fingerprint(
        identity,
        config,
        inventory,
        selection,
    )

    selection["selection_fingerprint"] = "b" * 64

    second = build_experiment_fingerprint(
        identity,
        config,
        inventory,
        selection,
    )

    assert first != second


def test_missing_dataset_cell(frozen):
    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "source": ["x = 1\n"],
            }
        ]
    }

    with pytest.raises(RuntimeError, match="processing cell"):
        integrate_dataset(
            notebook,
            frozen["selection"],
        )


def stage_pilot(parent, config, frozen):
    identity, inventory = parent

    return stage_frozen(
        notebook=load_json(SOURCE),
        parent_id="sft-pilot",
        trial_id="baseline",
        config=config,
        parent=identity,
        inventory=inventory,
        frozen=frozen,
        resolver_source=RESOLVER.read_text(encoding="utf-8"),
        run_id="dpo-sft-pilot-baseline-test-1",
    )


def test_stage_actual_notebook(parent, config, frozen):
    notebook, experiment = stage_pilot(
        parent,
        config,
        frozen,
    )

    assert validate_frozen_notebook(notebook)
    assert experiment["gpu_submitted"] is False
    assert experiment["dataset_selection"]["contamination_audit"]["passed"]


def test_frozen_selection_embedded(parent, config, frozen):
    notebook, experiment = stage_pilot(
        parent,
        config,
        frozen,
    )

    source = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )

    assert "FROZEN_DPO_SELECTION" in source
    assert "FROZEN_DPO_RUNTIME_VERIFICATION" in source

    assert (
        experiment["dataset_selection"]["selection_fingerprint"]
        == frozen["selection"]["selection_fingerprint"]
    )


def test_legacy_sampling_removed(parent, config, frozen):
    notebook, _ = stage_pilot(
        parent,
        config,
        frozen,
    )

    source = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )

    assert "processed = train_raw.map(" not in source


def test_runtime_verification_precedes_training(
    parent,
    config,
    frozen,
):
    notebook, _ = stage_pilot(
        parent,
        config,
        frozen,
    )

    source = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )

    assert source.index("FROZEN_DPO_RUNTIME_VERIFICATION = {") < source.index("trainer.train()")
