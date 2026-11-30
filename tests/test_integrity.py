import pytest

from alignlab.data.integrity import (
    DatasetRecord,
    build_manifest,
    compare_manifests,
    deterministic_split,
    fingerprint,
    from_alpaca,
    from_preference,
    normalize_text,
    verify_manifest,
)


def make_record(prompt, response="Answer"):
    return DatasetRecord(
        prompt=[{"role": "user", "content": prompt}],
        chosen=response,
    )


def make_manifest(records, name):
    return build_manifest(
        records=records,
        dataset_id="test/dataset",
        source_split="train",
        revision="test-revision",
        seed=42,
        split_name=name,
    )


def test_normalization():
    assert normalize_text("  HELLO   World ") == "hello world"


def test_unicode_normalization():
    assert normalize_text("ＡＢＣ") == "abc"


def test_fingerprint_determinism():
    assert fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1})


def test_prompt_overlap():
    train = make_manifest(
        [make_record("Explain gravity")],
        "train",
    )

    evaluation = make_manifest(
        [make_record("  EXPLAIN GRAVITY ", "Different answer")],
        "evaluation",
    )

    report = compare_manifests(train, evaluation)

    assert report["status"] == "contaminated"
    assert report["overlapping_unique_prompts"] == 1
    assert report["prompt_contamination_rate"] == 1.0


def test_clean_splits():
    train = make_manifest(
        [make_record("Question A")],
        "train",
    )

    evaluation = make_manifest(
        [make_record("Question B")],
        "evaluation",
    )

    report = compare_manifests(train, evaluation)

    assert report["status"] == "clean_exact_match"
    assert report["prompt_contamination_rate"] == 0.0


def test_response_overlap_is_not_prompt_leakage():
    train = make_manifest(
        [make_record("Question A", "Yes")],
        "train",
    )

    evaluation = make_manifest(
        [make_record("Question B", "Yes")],
        "evaluation",
    )

    report = compare_manifests(train, evaluation)

    assert report["overlapping_unique_responses"] == 1
    assert report["status"] == "clean_exact_match"


def test_duplicate_prompts():
    manifest = make_manifest(
        [
            make_record("Question"),
            make_record("question", "Different answer"),
        ],
        "train",
    )

    assert manifest["prompt_duplicates"]["duplicate_rows"] == 1
    assert manifest["record_duplicates"]["duplicate_rows"] == 0


def test_duplicate_records():
    record = make_record("Question")

    manifest = make_manifest([record, record], "train")

    assert manifest["record_duplicates"]["duplicate_rows"] == 1


def test_manifest_verification():
    manifest = make_manifest(
        [make_record("Question")],
        "train",
    )

    assert verify_manifest(manifest)

    manifest["num_examples"] = 100

    assert not verify_manifest(manifest)


def test_manifest_order_sensitivity():
    records = [
        make_record("Question A"),
        make_record("Question B"),
    ]

    first = make_manifest(records, "train")
    second = make_manifest(records[::-1], "train")

    assert first["dataset_fingerprint"] != second["dataset_fingerprint"]


def test_deterministic_split():
    records = [make_record(f"Question {index}") for index in range(100)]

    assert deterministic_split(records) == deterministic_split(records)


def test_grouped_split_prevents_prompt_leakage():
    records = [make_record(f"Question {index}") for index in range(100)]

    records.append(make_record("QUESTION 1", "Alternative answer"))

    train, validation = deterministic_split(records)

    train_hashes = {record.prompt_hash for record in train}
    validation_hashes = {record.prompt_hash for record in validation}

    assert not train_hashes.intersection(validation_hashes)
    assert len(train) + len(validation) == len(records)


def test_alpaca_conversion():
    record = from_alpaca(
        {
            "instruction": "Summarize",
            "input": "Example text",
            "output": "Summary",
        }
    )

    assert record.prompt[0]["content"] == ("Summarize\n\nInput:\nExample text")

    assert record.chosen == "Summary"


def test_preference_conversion():
    prompt = [{"role": "user", "content": "Question"}]

    record = from_preference(
        {
            "chosen": [
                *prompt,
                {"role": "assistant", "content": "Good"},
            ],
            "rejected": [
                *prompt,
                {"role": "assistant", "content": "Bad"},
            ],
        }
    )

    assert record.prompt == prompt
    assert record.chosen == "Good"
    assert record.rejected == "Bad"


def test_preference_prompt_mismatch():
    with pytest.raises(ValueError):
        from_preference(
            {
                "chosen": [
                    {"role": "user", "content": "A"},
                    {"role": "assistant", "content": "Good"},
                ],
                "rejected": [
                    {"role": "user", "content": "B"},
                    {"role": "assistant", "content": "Bad"},
                ],
            }
        )


def test_empty_evaluation():
    train = make_manifest([make_record("A")], "train")
    evaluation = make_manifest([], "evaluation")

    report = compare_manifests(train, evaluation)

    assert report["status"] == "empty_evaluation"
    assert report["prompt_contamination_rate"] is None


@pytest.mark.parametrize("fraction", [0, 1, -0.1, 1.1])
def test_invalid_split_fraction(fraction):
    with pytest.raises(ValueError):
        deterministic_split([], validation_fraction=fraction)
