import sys
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "scripts"),
)

from prepare_grpo_dataset import (  # noqa: E402
    audit_overlap,
    build_manifest,
    build_profile,
    build_record,
    deduplicate_records,
    extract_ground_truth,
    fingerprint,
    normalize_question,
    require_revision,
    select_pools,
    write_profile,
)

REVISION = "a" * 40


def make_records(count, split="train", offset=0):
    return [
        build_record(
            {
                "question": f"What is {index + offset} plus one?",
                "answer": f"Add one.\n#### {index + offset + 1}",
            },
            split,
            index,
        )
        for index in range(count)
    ]


@pytest.mark.parametrize(
    ("solution", "expected"),
    [
        ("Reasoning\n#### 42", "42"),
        ("Reasoning\n#### 1,250", "1250"),
        ("Reasoning\n#### -5", "-5"),
        ("Reasoning\n#### 0.5", "1/2"),
        ("Reasoning\n#### 2/4", "1/2"),
    ],
)
def test_ground_truth(solution, expected):
    assert extract_ground_truth(solution) == expected


@pytest.mark.parametrize(
    "solution",
    [
        "",
        "42",
        "#### unknown",
        "#### 1/0",
        "#### 42\n#### 43",
    ],
)
def test_invalid_ground_truth(solution):
    with pytest.raises(ValueError):
        extract_ground_truth(solution)


def test_question_normalization():
    assert normalize_question("  WHAT   is  2? ") == (normalize_question("what is 2?"))


def test_fingerprint_deterministic():
    assert fingerprint({"a": 1, "b": 2}) == (fingerprint({"b": 2, "a": 1}))


@pytest.mark.parametrize(
    "revision",
    ["main", "latest", "", "a" * 39, "g" * 40],
)
def test_mutable_revision_rejected(revision):
    with pytest.raises(ValueError):
        require_revision(revision)


def test_immutable_revision():
    assert require_revision(REVISION) == REVISION


def test_record_identity():
    record = make_records(1)[0]

    assert record["answer"] == "1"
    assert len(record["question_hash"]) == 64
    assert len(record["record_hash"]) == 64
    assert len(record["prompt"]) == 2


def test_duplicate_removal():
    records = make_records(5)

    unique, duplicates = deduplicate_records(records + [records[0]])

    assert len(unique) == 5
    assert duplicates == 1


def test_conflicting_duplicate_rejected():
    records = make_records(1)

    duplicate = {
        **records[0],
        "answer": "999",
    }

    with pytest.raises(ValueError, match="conflicting"):
        deduplicate_records(records + [duplicate])


def test_overlap_detected():
    records = make_records(5)

    audit = audit_overlap(
        records[:3],
        records[2:],
    )

    assert not audit["passed"]
    assert audit["question_overlap_count"] == 1
    assert audit["record_overlap_count"] == 1


def test_disjoint_records():
    audit = audit_overlap(
        make_records(5),
        make_records(5, offset=100),
    )

    assert audit["passed"]


def test_deterministic_selection():
    training = make_records(50)
    test = make_records(10, "test", offset=100)

    first = select_pools(training, test, 20, 10, 42)
    second = select_pools(training, test, 20, 10, 42)

    assert first == second


def test_test_overlap_removed():
    training = make_records(50)
    test = make_records(5, "test")

    pools = select_pools(
        training,
        test,
        20,
        10,
        42,
    )

    assert pools["excluded_test_overlap"] == 5

    assert all(audit["passed"] for audit in pools["audits"].values())


def test_insufficient_data_rejected():
    with pytest.raises(ValueError, match="Insufficient"):
        select_pools(
            make_records(10),
            make_records(2, "test", offset=100),
            10,
            5,
            42,
        )


def test_manifest_order_sensitive():
    records = make_records(5)

    first = build_manifest(
        records,
        "example/dataset",
        REVISION,
        "training",
        42,
    )

    second = build_manifest(
        list(reversed(records)),
        "example/dataset",
        REVISION,
        "training",
        42,
    )

    assert first["manifest_fingerprint"] != (second["manifest_fingerprint"])


@pytest.fixture
def prepared():
    test = make_records(10, "test", offset=100)

    pools = select_pools(
        make_records(100),
        test,
        50,
        20,
        42,
    )

    config = {
        "id": "example/dataset",
        "configuration": "main",
        "selection_seed": 42,
    }

    return pools, test, config


def test_nested_profiles(prepared):
    pools, test, config = prepared

    smoke = build_profile(
        "smoke",
        {
            "training_examples": 5,
            "validation_examples": 2,
        },
        pools,
        test,
        config,
        REVISION,
    )

    research = build_profile(
        "research",
        {
            "training_examples": 50,
            "validation_examples": 20,
        },
        pools,
        test,
        config,
        REVISION,
    )

    assert smoke["training"] == research["training"][:5]
    assert smoke["validation"] == research["validation"][:2]


def test_training_seed_independent(prepared):
    pools, test, config = prepared

    configuration = {
        "training_examples": 5,
        "validation_examples": 2,
        "seed": 42,
    }

    first = build_profile(
        "smoke",
        configuration,
        pools,
        test,
        config,
        REVISION,
    )

    second = build_profile(
        "smoke",
        {**configuration, "seed": 123},
        pools,
        test,
        config,
        REVISION,
    )

    assert first["selection"] == second["selection"]


def test_artifact_publication(prepared, tmp_path):
    pools, test, config = prepared

    profile = build_profile(
        "smoke",
        {
            "training_examples": 5,
            "validation_examples": 2,
        },
        pools,
        test,
        config,
        REVISION,
    )

    directory = write_profile(tmp_path, profile)

    assert (directory / "selection.json").is_file()
    assert (directory / "training.json").is_file()
    assert (directory / "validation.json").is_file()
    assert (directory / "manifests/test.json").is_file()
    assert (directory / "artifact_inventory.json").is_file()

    assert not (directory / "test.json").exists()
