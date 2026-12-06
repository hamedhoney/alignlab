import argparse
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

from alignlab.rewards.answer_parser import parse_answer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/grpo-profiles.json"
OUTPUT = ROOT / "results/grpo-dataset-selection"

SYSTEM_PROMPT = (
    "Solve the mathematical problem carefully. "
    "End your response with a single line in the format "
    "'Final answer: NUMBER'."
)


def load_json(path):
    """Load a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, payload):
    """Write a deterministic JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def fingerprint(payload):
    """Calculate a canonical JSON fingerprint."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def normalize_question(question):
    """Normalize questions for exact-match overlap detection."""
    question = unicodedata.normalize("NFKC", question)
    return " ".join(question.casefold().split())


def require_revision(revision):
    """Require an immutable Hugging Face commit SHA."""
    if not isinstance(revision, str):
        raise ValueError("Missing dataset revision")

    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Dataset revision must be immutable")

    return revision


def extract_ground_truth(solution):
    """Extract and normalize the official GSM8K answer."""
    if not isinstance(solution, str):
        raise ValueError("Invalid GSM8K solution")

    if solution.count("####") != 1:
        raise ValueError("Expected exactly one GSM8K answer marker")

    _, answer = solution.rsplit("####", 1)
    parsed = parse_answer(answer.strip())

    if not parsed.valid:
        raise ValueError(f"Invalid ground truth: {answer!r}")

    return str(parsed.value)


def build_record(example, source_split, source_index):
    """Convert a GSM8K example into a verified GRPO record."""
    question = example["question"].strip()
    solution = example["answer"]

    if not question:
        raise ValueError("Empty reasoning question")

    answer = extract_ground_truth(solution)

    question_hash = fingerprint(normalize_question(question))

    record_hash = fingerprint(
        {
            "question": question,
            "answer": answer,
        }
    )

    return {
        "source_split": source_split,
        "source_index": source_index,
        "question": question,
        "answer": answer,
        "question_hash": question_hash,
        "record_hash": record_hash,
        "prompt": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
    }


def prepare_records(dataset, split):
    """Prepare all source records without silently skipping errors."""
    return [build_record(example, split, index) for index, example in enumerate(dataset)]


def deduplicate_records(records):
    """Remove exact normalized-question duplicates."""
    unique = {}
    duplicates = 0

    for record in records:
        key = record["question_hash"]

        if key in unique:
            previous = unique[key]

            if previous["answer"] != record["answer"]:
                raise ValueError("Duplicate question has conflicting answers")

            duplicates += 1
            continue

        unique[key] = record

    return list(unique.values()), duplicates


def audit_overlap(left, right):
    """Audit exact question and record overlap."""
    left_questions = {record["question_hash"] for record in left}
    right_questions = {record["question_hash"] for record in right}

    left_records = {record["record_hash"] for record in left}
    right_records = {record["record_hash"] for record in right}

    question_overlap = sorted(left_questions & right_questions)

    record_overlap = sorted(left_records & right_records)

    return {
        "question_overlap_count": len(question_overlap),
        "record_overlap_count": len(record_overlap),
        "question_overlap": question_overlap,
        "record_overlap": record_overlap,
        "passed": not question_overlap and not record_overlap,
    }


def select_pools(
    training_records,
    test_records,
    training_size,
    validation_size,
    seed,
):
    """Create disjoint deterministic training and validation pools."""
    if training_size <= 0 or validation_size <= 0:
        raise ValueError("Pool sizes must be positive")

    unique, duplicates = deduplicate_records(training_records)

    test_hashes = {record["question_hash"] for record in test_records}

    eligible = [record for record in unique if record["question_hash"] not in test_hashes]

    excluded = len(unique) - len(eligible)

    if len(eligible) < training_size + validation_size:
        raise ValueError("Insufficient eligible reasoning records")

    generator = random.Random(seed)
    generator.shuffle(eligible)

    training = eligible[:training_size]

    validation = eligible[training_size : training_size + validation_size]

    audits = {
        "training_validation": audit_overlap(
            training,
            validation,
        ),
        "training_test": audit_overlap(
            training,
            test_records,
        ),
        "validation_test": audit_overlap(
            validation,
            test_records,
        ),
    }

    if not all(audit["passed"] for audit in audits.values()):
        raise ValueError("Dataset contamination audit failed")

    return {
        "training": training,
        "validation": validation,
        "duplicate_training_questions": duplicates,
        "excluded_test_overlap": excluded,
        "audits": audits,
    }


def build_manifest(records, dataset_id, revision, split, seed):
    """Build an ordered dataset manifest."""
    payload = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "revision": require_revision(revision),
        "split": split,
        "selection_seed": seed,
        "num_examples": len(records),
        "source_indices": [record["source_index"] for record in records],
        "question_hashes": [record["question_hash"] for record in records],
        "record_hashes": [record["record_hash"] for record in records],
        "content_fingerprint": fingerprint(records),
    }

    payload["manifest_fingerprint"] = fingerprint(payload)

    return payload


def build_profile(
    profile,
    configuration,
    pools,
    test_records,
    dataset_config,
    revision,
):
    """Create one frozen GRPO profile."""
    training_count = configuration["training_examples"]
    validation_count = configuration["validation_examples"]

    if not 0 < training_count <= len(pools["training"]):
        raise ValueError("Invalid profile training size")

    if not 0 < validation_count <= len(pools["validation"]):
        raise ValueError("Invalid profile validation size")

    training = pools["training"][:training_count]
    validation = pools["validation"][:validation_count]

    seed = dataset_config["selection_seed"]
    dataset_id = dataset_config["id"]

    manifests = {
        split: build_manifest(
            records,
            dataset_id,
            revision,
            split,
            seed,
        )
        for split, records in (
            ("training", training),
            ("validation", validation),
            ("test", test_records),
        )
    }

    audits = {
        "training_validation": audit_overlap(
            training,
            validation,
        ),
        "training_test": audit_overlap(
            training,
            test_records,
        ),
        "validation_test": audit_overlap(
            validation,
            test_records,
        ),
    }

    selection = {
        "schema_version": 1,
        "experiment_type": "frozen_grpo_dataset",
        "profile": profile,
        "dataset_id": dataset_id,
        "dataset_revision": revision,
        "dataset_configuration": dataset_config["configuration"],
        "selection_seed": seed,
        "training_examples": len(training),
        "validation_examples": len(validation),
        "test_examples": len(test_records),
        "system_prompt": SYSTEM_PROMPT,
        "manifests": {
            split: manifest["manifest_fingerprint"] for split, manifest in manifests.items()
        },
        "contamination_audit": audits,
        "passed": all(audit["passed"] for audit in audits.values()),
    }

    selection["selection_fingerprint"] = fingerprint(selection)

    if not selection["passed"]:
        raise ValueError("Profile contamination audit failed")

    return {
        "selection": selection,
        "manifests": manifests,
        "training": training,
        "validation": validation,
    }


def write_profile(output, profile):
    """Publish a frozen dataset selection locally."""
    selection = profile["selection"]

    directory = output / selection["profile"] / selection["selection_fingerprint"]

    save_json(directory / "selection.json", selection)

    for split, manifest in profile["manifests"].items():
        save_json(
            directory / "manifests" / f"{split}.json",
            manifest,
        )

    save_json(
        directory / "training.json",
        profile["training"],
    )

    save_json(
        directory / "validation.json",
        profile["validation"],
    )

    inventory = {}

    for path in sorted(directory.rglob("*.json")):
        if path.name == "artifact_inventory.json":
            continue

        inventory[path.relative_to(directory).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    save_json(
        directory / "artifact_inventory.json",
        inventory,
    )

    return directory


def resolve_dataset_revision(dataset_id, revision):
    """Resolve the initial dataset revision to a commit SHA."""
    from huggingface_hub import HfApi

    if revision:
        return require_revision(revision)

    info = HfApi().dataset_info(dataset_id)

    return require_revision(info.sha)


def main():
    """Prepare all configured GRPO dataset profiles."""
    from datasets import load_dataset

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
    )

    parser.add_argument("--revision")

    args = parser.parse_args()

    config = load_json(args.config)
    dataset_config = config["dataset"]

    revision = resolve_dataset_revision(
        dataset_config["id"],
        args.revision,
    )

    lock_path = args.output / "dataset_revision.json"

    if lock_path.exists():
        previous = load_json(lock_path)

        if previous["revision"] != revision:
            raise ValueError("Dataset revision changed; use the existing pinned revision")

        if previous["dataset_id"] != dataset_config["id"]:
            raise ValueError("Dataset identity changed")

    dataset = load_dataset(
        dataset_config["id"],
        dataset_config["configuration"],
        revision=revision,
    )

    training_records = prepare_records(
        dataset[dataset_config["training_split"]],
        dataset_config["training_split"],
    )

    test_records = prepare_records(
        dataset[dataset_config["test_split"]],
        dataset_config["test_split"],
    )

    if len(test_records) != dataset_config["expected_test_examples"]:
        raise ValueError("Unexpected test dataset size")

    unique_test, duplicates = deduplicate_records(test_records)

    if duplicates or len(unique_test) != len(test_records):
        raise ValueError("Duplicate questions in test benchmark")

    pools = select_pools(
        training_records,
        test_records,
        dataset_config["training_pool_size"],
        dataset_config["validation_pool_size"],
        dataset_config["selection_seed"],
    )

    reports = {}

    for name, configuration in config["profiles"].items():
        profile = build_profile(
            name,
            configuration,
            pools,
            test_records,
            dataset_config,
            revision,
        )

        directory = write_profile(args.output, profile)

        reports[name] = {
            "selection": profile["selection"],
            "directory": str(directory.relative_to(args.output)),
        }

    save_json(
        lock_path,
        {
            "dataset_id": dataset_config["id"],
            "revision": revision,
        },
    )

    summary = {
        "schema_version": 1,
        "experiment_type": "grpo_dataset_preparation",
        "dataset_id": dataset_config["id"],
        "dataset_revision": revision,
        "source_training_examples": len(training_records),
        "source_test_examples": len(test_records),
        "duplicate_training_questions": (pools["duplicate_training_questions"]),
        "excluded_test_overlap": pools["excluded_test_overlap"],
        "profiles": reports,
        "internal_contamination_audit_passed": True,
        "cross_dataset_contamination_audit_passed": False,
        "gpu_submitted": False,
        "passed": True,
    }

    save_json(args.output / "summary.json", summary)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
