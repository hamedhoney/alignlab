from copy import deepcopy

import pytest

from alignlab.lineage import (
    ancestors,
    build_graph,
    children_map,
    descendants,
    filter_models,
    inspect_model,
    model_depth,
    summarize_registry,
    validate_lineage,
)


@pytest.fixture
def models():
    return {
        "qwen3-base": {
            "method": "base",
            "status": "pinned",
            "parent": None,
        },
        "sft-smoke": {
            "method": "sft",
            "status": "verified",
            "parent": "qwen3-base",
            "training_examples": 100,
        },
        "sft-pilot": {
            "method": "sft",
            "status": "verified",
            "parent": "qwen3-base",
            "training_examples": 2000,
        },
        "sft-research": {
            "method": "sft",
            "status": "training",
            "parent": "qwen3-base",
        },
        "dpo-smoke": {
            "method": "dpo",
            "status": "runtime_validated",
            "parent": "sft-smoke",
        },
    }


def test_valid_lineage(models):
    assert validate_lineage(models)


def test_empty_registry():
    with pytest.raises(ValueError, match="Empty"):
        validate_lineage({})


def test_unknown_method(models):
    models["sft-pilot"]["method"] = "unknown"

    with pytest.raises(ValueError, match="method"):
        validate_lineage(models)


def test_missing_parent(models):
    models["sft-pilot"]["parent"] = None

    with pytest.raises(ValueError, match="Missing parent"):
        validate_lineage(models)


def test_unknown_parent(models):
    models["sft-pilot"]["parent"] = "missing"

    with pytest.raises(ValueError, match="Unknown parent"):
        validate_lineage(models)


def test_base_parent_rejected(models):
    models["qwen3-base"]["parent"] = "sft-pilot"

    with pytest.raises(ValueError, match="Base model"):
        validate_lineage(models)


def test_self_reference(models):
    models["sft-pilot"]["parent"] = "sft-pilot"

    with pytest.raises(ValueError, match="Self-referencing"):
        validate_lineage(models)


def test_cycle_rejected(models):
    models["sft-smoke"]["parent"] = "dpo-smoke"

    with pytest.raises(ValueError, match="cycle"):
        validate_lineage(models)


def test_ancestors(models):
    assert ancestors(models, "dpo-smoke") == [
        "qwen3-base",
        "sft-smoke",
        "dpo-smoke",
    ]


def test_root_ancestry(models):
    assert ancestors(models, "qwen3-base") == ["qwen3-base"]


def test_unknown_model(models):
    with pytest.raises(ValueError, match="Unknown model"):
        ancestors(models, "missing")


def test_children(models):
    children = children_map(models)

    assert children["qwen3-base"] == [
        "sft-pilot",
        "sft-research",
        "sft-smoke",
    ]

    assert children["sft-smoke"] == ["dpo-smoke"]


def test_descendants(models):
    result = descendants(models, "qwen3-base")

    assert set(result) == {
        "sft-smoke",
        "sft-pilot",
        "sft-research",
        "dpo-smoke",
    }


def test_leaf_descendants(models):
    assert descendants(models, "dpo-smoke") == []


def test_depth(models):
    assert model_depth(models, "qwen3-base") == 0
    assert model_depth(models, "sft-pilot") == 1
    assert model_depth(models, "dpo-smoke") == 2


def test_graph(models):
    graph = build_graph(models)

    assert graph["passed"]
    assert len(graph["nodes"]) == 5
    assert len(graph["edges"]) == 4
    assert graph["maximum_depth"] == 2


def test_graph_deterministic(models):
    reversed_models = dict(reversed(list(models.items())))

    assert build_graph(models) == build_graph(reversed_models)


def test_unique_node_positions(models):
    graph = build_graph(models)

    positions = {(node["x"], node["y"]) for node in graph["nodes"]}

    assert len(positions) == len(models)


def test_filter_methods(models):
    filtered = filter_models(
        models,
        methods=["dpo"],
    )

    assert set(filtered) == {
        "qwen3-base",
        "sft-smoke",
        "dpo-smoke",
    }


def test_filter_status(models):
    filtered = filter_models(
        models,
        statuses=["verified"],
    )

    assert set(filtered) == {
        "qwen3-base",
        "sft-smoke",
        "sft-pilot",
    }


def test_empty_filter(models):
    assert (
        filter_models(
            models,
            methods=[],
        )
        == {}
    )


def test_registry_summary(models):
    summary = summarize_registry(models)

    assert summary["total_models"] == 5
    assert summary["methods"]["sft"] == 3
    assert summary["statuses"]["verified"] == 2
    assert summary["maximum_depth"] == 2


def test_leaf_models(models):
    summary = summarize_registry(models)

    assert set(summary["leaf_models"]) == {
        "sft-pilot",
        "sft-research",
        "dpo-smoke",
    }


def test_inspect_model(models):
    result = inspect_model(models, "sft-smoke")

    assert result["training_examples"] == 100
    assert result["children"] == ["dpo-smoke"]
    assert result["ancestors"] == ["qwen3-base"]


def test_optional_provenance(models):
    result = inspect_model(models, "sft-pilot")

    assert result["revision"] is None
    assert result["adapter_fingerprint"] is None
    assert result["distribution_verified"] is False


def test_inputs_unchanged(models):
    original = deepcopy(models)

    build_graph(models)
    summarize_registry(models)
    filter_models(models, methods=["dpo"])
    inspect_model(models, "sft-pilot")

    assert models == original
