import hashlib
import json
import random
import re
from copy import deepcopy

DATASET_ID = "trl-lib/ultrafeedback_binarized"
DATASET_REVISION = "47124cb5778f5d50de1c7676a412828f3ea7c555"

BENCHMARK_ID = "ultrafeedback-clean-v1"

BENCHMARK_FINGERPRINT = "2a97df3bf9565a3c8f73ca0e20f6492c863496fcdd17f6f03783615d8d79638c"


def canonical_hash(payload):
    """Calculate a deterministic SHA-256 fingerprint."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def validate_hash(value):
    """Validate a SHA-256 fingerprint."""
    if not isinstance(value, str):
        raise ValueError("Invalid fingerprint type")

    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Invalid SHA-256 fingerprint")


def validate_hashes(values):
    """Validate a collection of fingerprints."""
    if not isinstance(values, (list, tuple, set)):
        raise ValueError("Expected a fingerprint collection")

    for value in values:
        validate_hash(value)


def manifest_prompt_hashes(manifest):
    """Extract prompt hashes from an existing dataset manifest."""
    hashes = manifest.get("prompt_hashes")

    if not isinstance(hashes, list):
        raise ValueError("Manifest does not contain prompt_hashes")

    validate_hashes(hashes)

    if not hashes:
        raise ValueError("Empty manifest prompt inventory")

    return set(hashes)


def manifest_record_hashes(manifest):
    """Extract record hashes from a dataset manifest."""
    hashes = manifest.get("record_hashes")

    if not isinstance(hashes, list):
        raise ValueError("Manifest does not contain record_hashes")

    validate_hashes(hashes)

    if not hashes:
        raise ValueError("Empty manifest record inventory")

    return set(hashes)


def validate_candidates(candidates):
    """Validate candidate preference record identities."""
    indices = set()

    for candidate in candidates:
        index = candidate["index"]

        if type(index) is not int or index < 0:
            raise ValueError("Invalid candidate index")

        if index in indices:
            raise ValueError("Duplicate candidate index")

        indices.add(index)

        validate_hash(candidate["prompt_hash"])
        validate_hash(candidate["record_hash"])


def validate_benchmark(selection):
    """Require the existing immutable evaluation selection."""
    if selection["benchmark_id"] != BENCHMARK_ID:
        raise ValueError("Unexpected benchmark identity")

    if selection["selection_fingerprint"] != BENCHMARK_FINGERPRINT:
        raise ValueError("Benchmark fingerprint mismatch")

    if selection["dataset_id"] != DATASET_ID:
        raise ValueError("Benchmark dataset mismatch")

    if selection["dataset_revision"] != DATASET_REVISION:
        raise ValueError("Benchmark revision mismatch")

    if selection["source_split"] != "test":
        raise ValueError("Unexpected benchmark split")

    indices = selection["selected_indices"]

    if len(indices) != 500 or len(set(indices)) != 500:
        raise ValueError("Invalid benchmark selection")

    if any(type(index) is not int or index < 0 for index in indices):
        raise ValueError("Invalid benchmark index")


def select_candidates(
    candidates,
    count,
    seed,
    forbidden_prompts,
    forbidden_records,
):
    """Select deterministic, unique, nonoverlapping records."""
    validate_candidates(candidates)

    if type(count) is not int or count <= 0:
        raise ValueError("Invalid selection size")

    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid selection seed")

    validate_hashes(forbidden_prompts)
    validate_hashes(forbidden_records)

    ordered = sorted(
        candidates,
        key=lambda candidate: candidate["index"],
    )

    random.Random(seed).shuffle(ordered)

    prompts = set(forbidden_prompts)
    records = set(forbidden_records)

    selected = []
    excluded = 0

    for candidate in ordered:
        prompt = candidate["prompt_hash"]
        record = candidate["record_hash"]

        if prompt in prompts or record in records:
            excluded += 1
            continue

        selected.append(deepcopy(candidate))

        prompts.add(prompt)
        records.add(record)

        if len(selected) == count:
            break

    if len(selected) != count:
        raise RuntimeError(f"Insufficient clean examples: {len(selected)}/{count}")

    return {
        "selected": selected,
        "selected_count": len(selected),
        "excluded_count": excluded,
    }


def selected_hashes(selection, field):
    """Return selected record fingerprints."""
    return {candidate[field] for candidate in selection["selected"]}


def overlap_report(first, second, name):
    """Report exact fingerprint overlap."""
    overlap = sorted(set(first).intersection(second))

    return {
        "comparison": name,
        "overlap_count": len(overlap),
        "overlap_hashes": overlap,
        "passed": not overlap,
    }


def build_selection(
    candidates,
    benchmark_prompts,
    benchmark_records,
    parent_training_prompts,
    parent_validation_prompts,
    parent_identity,
    training_count=2000,
    validation_count=200,
    seed=42,
):
    """Build a frozen DPO training and validation selection."""
    for values in (
        benchmark_prompts,
        benchmark_records,
        parent_training_prompts,
        parent_validation_prompts,
    ):
        validate_hashes(values)

    if not benchmark_prompts or not benchmark_records:
        raise ValueError("Empty benchmark fingerprint inventory")

    if not parent_training_prompts or not parent_validation_prompts:
        raise ValueError("Empty parent fingerprint inventory")

    parent_audit = overlap_report(
        parent_training_prompts,
        benchmark_prompts,
        "sft_training_vs_benchmark",
    )

    parent_validation_audit = overlap_report(
        parent_validation_prompts,
        benchmark_prompts,
        "sft_validation_vs_benchmark",
    )

    if not parent_audit["passed"]:
        raise RuntimeError("SFT parent training overlaps benchmark")

    if not parent_validation_audit["passed"]:
        raise RuntimeError("SFT parent validation overlaps benchmark")

    validation = select_candidates(
        candidates=candidates,
        count=validation_count,
        seed=seed,
        forbidden_prompts=(
            set(benchmark_prompts) | set(parent_training_prompts) | set(parent_validation_prompts)
        ),
        forbidden_records=set(benchmark_records),
    )

    validation_prompts = selected_hashes(
        validation,
        "prompt_hash",
    )

    validation_records = selected_hashes(
        validation,
        "record_hash",
    )

    training = select_candidates(
        candidates=candidates,
        count=training_count,
        seed=seed + 1,
        forbidden_prompts=(set(benchmark_prompts) | validation_prompts),
        forbidden_records=(set(benchmark_records) | validation_records),
    )

    training_prompts = selected_hashes(
        training,
        "prompt_hash",
    )

    training_records = selected_hashes(
        training,
        "record_hash",
    )

    audits = [
        parent_audit,
        parent_validation_audit,
        overlap_report(
            training_prompts,
            validation_prompts,
            "dpo_training_vs_validation_prompts",
        ),
        overlap_report(
            training_records,
            validation_records,
            "dpo_training_vs_validation_records",
        ),
        overlap_report(
            training_prompts,
            benchmark_prompts,
            "dpo_training_vs_benchmark_prompts",
        ),
        overlap_report(
            training_records,
            benchmark_records,
            "dpo_training_vs_benchmark_records",
        ),
        overlap_report(
            validation_prompts,
            benchmark_prompts,
            "dpo_validation_vs_benchmark_prompts",
        ),
        overlap_report(
            validation_records,
            benchmark_records,
            "dpo_validation_vs_benchmark_records",
        ),
        overlap_report(
            validation_prompts,
            parent_training_prompts,
            "dpo_validation_vs_sft_training",
        ),
        overlap_report(
            validation_prompts,
            parent_validation_prompts,
            "dpo_validation_vs_sft_validation",
        ),
    ]

    if not all(audit["passed"] for audit in audits):
        raise RuntimeError("DPO contamination audit failed")

    payload = {
        "schema_version": 1,
        "experiment_type": "frozen_dpo_selection",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "source_split": "train",
        "benchmark_id": BENCHMARK_ID,
        "benchmark_selection_fingerprint": BENCHMARK_FINGERPRINT,
        "parent": deepcopy(parent_identity),
        "seed": seed,
        "training": training,
        "validation": validation,
        "audits": audits,
        "passed": True,
    }

    payload["selection_fingerprint"] = canonical_hash(payload)

    return payload


def verify_selection(selection):
    """Verify selection identity and internal split integrity."""
    payload = deepcopy(selection)

    expected = payload.pop("selection_fingerprint")

    validate_hash(expected)

    if canonical_hash(payload) != expected:
        raise ValueError("Selection fingerprint mismatch")

    if payload.get("passed") is not True:
        raise ValueError("Selection audit failed")

    if payload["dataset_id"] != DATASET_ID:
        raise ValueError("Selection dataset mismatch")

    if payload["dataset_revision"] != DATASET_REVISION:
        raise ValueError("Selection revision mismatch")

    if payload["source_split"] != "train":
        raise ValueError("Selection split mismatch")

    if payload["benchmark_id"] != BENCHMARK_ID:
        raise ValueError("Selection benchmark mismatch")

    if payload["benchmark_selection_fingerprint"] != BENCHMARK_FINGERPRINT:
        raise ValueError("Selection benchmark fingerprint mismatch")

    if not payload["audits"]:
        raise ValueError("Missing contamination audits")

    for audit in payload["audits"]:
        if audit["passed"] is not True:
            raise ValueError("Contamination audit failed")

        if audit["overlap_count"] != 0:
            raise ValueError("Nonzero contamination overlap")

        if audit["overlap_hashes"]:
            raise ValueError("Unexpected overlapping fingerprints")

    for name in ("training", "validation"):
        split = payload[name]

        candidates = split["selected"]

        validate_candidates(candidates)

        if len(candidates) != split["selected_count"]:
            raise ValueError("Selection count mismatch")

        if len(selected_hashes(split, "prompt_hash")) != len(candidates):
            raise ValueError("Duplicate selected prompt")

        if len(selected_hashes(split, "record_hash")) != len(candidates):
            raise ValueError("Duplicate selected record")

    training = payload["training"]
    validation = payload["validation"]

    train_indices = {item["index"] for item in training["selected"]}

    eval_indices = {item["index"] for item in validation["selected"]}

    if train_indices.intersection(eval_indices):
        raise ValueError("Training and validation indices overlap")

    for field in ("prompt_hash", "record_hash"):
        if selected_hashes(training, field).intersection(selected_hashes(validation, field)):
            raise ValueError(f"Training and validation overlap: {field}")

    return True
