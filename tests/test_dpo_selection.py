from copy import deepcopy

import pytest

from alignlab.data.dpo_selection import (
    build_selection,
    canonical_hash,
    select_candidates,
    verify_selection,
)


def fingerprint(value):
    return canonical_hash({"value": value})


@pytest.fixture
def candidates():
    return [
        {
            "index": index,
            "prompt_hash": fingerprint(f"prompt-{index}"),
            "record_hash": fingerprint(f"record-{index}"),
        }
        for index in range(100)
    ]


@pytest.fixture
def arguments(candidates):
    return {
        "candidates": candidates,
        "benchmark_prompts": {
            fingerprint("prompt-0"),
            fingerprint("prompt-1"),
        },
        "benchmark_records": {
            fingerprint("record-0"),
            fingerprint("record-1"),
        },
        "parent_training_prompts": {
            fingerprint("prompt-2"),
            fingerprint("prompt-3"),
        },
        "parent_validation_prompts": {
            fingerprint("prompt-4"),
        },
        "parent_identity": {
            "model_id": "sft-pilot",
            "adapter_fingerprint": "a" * 64,
        },
        "training_count": 40,
        "validation_count": 10,
        "seed": 42,
    }


def test_valid_selection(arguments):
    selection = build_selection(**arguments)

    assert selection["passed"]
    assert verify_selection(selection)
    assert selection["training"]["selected_count"] == 40
    assert selection["validation"]["selected_count"] == 10


def test_deterministic_selection(arguments):
    first = build_selection(**arguments)
    second = build_selection(**arguments)

    assert first == second


def test_input_order_independent(arguments):
    first = build_selection(**arguments)

    arguments["candidates"] = list(reversed(arguments["candidates"]))

    second = build_selection(**arguments)

    assert first == second


def test_different_seed(arguments):
    first = build_selection(**arguments)

    arguments["seed"] = 123

    second = build_selection(**arguments)

    assert first["selection_fingerprint"] != second["selection_fingerprint"]


def test_training_validation_disjoint(arguments):
    selection = build_selection(**arguments)

    training = {item["index"] for item in selection["training"]["selected"]}

    validation = {item["index"] for item in selection["validation"]["selected"]}

    assert not training.intersection(validation)


def test_benchmark_excluded(arguments):
    selection = build_selection(**arguments)

    for split in ("training", "validation"):
        prompts = {item["prompt_hash"] for item in selection[split]["selected"]}

        assert not prompts.intersection(arguments["benchmark_prompts"])


def test_parent_training_excluded_from_validation(arguments):
    selection = build_selection(**arguments)

    prompts = {item["prompt_hash"] for item in selection["validation"]["selected"]}

    assert not prompts.intersection(arguments["parent_training_prompts"])


def test_parent_validation_excluded(arguments):
    selection = build_selection(**arguments)

    prompts = {item["prompt_hash"] for item in selection["validation"]["selected"]}

    assert not prompts.intersection(arguments["parent_validation_prompts"])


def test_contaminated_parent_rejected(arguments):
    arguments["parent_training_prompts"].add(fingerprint("prompt-0"))

    with pytest.raises(RuntimeError, match="training overlaps"):
        build_selection(**arguments)


def test_contaminated_parent_validation_rejected(arguments):
    arguments["parent_validation_prompts"].add(fingerprint("prompt-0"))

    with pytest.raises(RuntimeError, match="validation overlaps"):
        build_selection(**arguments)


def test_insufficient_examples(arguments):
    arguments["training_count"] = 1000

    with pytest.raises(RuntimeError, match="Insufficient"):
        build_selection(**arguments)


def test_duplicate_prompt_excluded(candidates):
    candidates[1]["prompt_hash"] = candidates[0]["prompt_hash"]

    selection = select_candidates(
        candidates,
        count=99,
        seed=42,
        forbidden_prompts=set(),
        forbidden_records=set(),
    )

    prompts = {item["prompt_hash"] for item in selection["selected"]}

    assert len(prompts) == 99


def test_duplicate_record_excluded(candidates):
    candidates[1]["record_hash"] = candidates[0]["record_hash"]

    selection = select_candidates(
        candidates,
        count=99,
        seed=42,
        forbidden_prompts=set(),
        forbidden_records=set(),
    )

    records = {item["record_hash"] for item in selection["selected"]}

    assert len(records) == 99


def test_duplicate_index_rejected(candidates):
    candidates[1]["index"] = candidates[0]["index"]

    with pytest.raises(ValueError, match="Duplicate candidate"):
        select_candidates(
            candidates,
            count=10,
            seed=42,
            forbidden_prompts=set(),
            forbidden_records=set(),
        )


def test_modified_selection_rejected(arguments):
    selection = build_selection(**arguments)

    selection["seed"] = 999

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        verify_selection(selection)


def test_invalid_candidate_hash(arguments):
    arguments["candidates"][0]["prompt_hash"] = "invalid"

    with pytest.raises(ValueError, match="SHA-256"):
        build_selection(**arguments)


def test_parent_changes_fingerprint(arguments):
    first = build_selection(**arguments)

    arguments["parent_identity"]["adapter_fingerprint"] = "b" * 64

    second = build_selection(**arguments)

    assert first["selection_fingerprint"] != second["selection_fingerprint"]


def test_input_unchanged(arguments):
    before = deepcopy(arguments)

    build_selection(**arguments)

    assert arguments == before


def test_all_audits_pass(arguments):
    selection = build_selection(**arguments)

    assert len(selection["audits"]) == 10

    for audit in selection["audits"]:
        assert audit["passed"]
        assert audit["overlap_count"] == 0


def test_empty_benchmark_rejected(arguments):
    arguments["benchmark_prompts"] = set()

    with pytest.raises(ValueError, match="Empty benchmark"):
        build_selection(**arguments)
