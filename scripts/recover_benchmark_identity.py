import argparse
import json
from collections import defaultdict
from pathlib import Path

from prepare_dpo_dataset import BENCHMARK, build_source_manifest

from alignlab.data.dpo_selection import (
    DATASET_ID,
    DATASET_REVISION,
    validate_benchmark,
)


def compare_identity(manifest, benchmark):
    """Compare ordered benchmark fingerprints."""
    prompts = manifest["prompt_hashes"]
    records = manifest["record_hashes"]

    expected_prompts = benchmark["prompt_hashes"]
    expected_records = benchmark["record_hashes"]

    return {
        "prompt_membership_matches": len(set(prompts) & set(expected_prompts)),
        "record_membership_matches": len(set(records) & set(expected_records)),
        "ordered_prompt_match": prompts == expected_prompts,
        "ordered_record_match": records == expected_records,
        "passed": (prompts == expected_prompts and records == expected_records),
    }


def recover_by_hash(dataset, benchmark):
    """Recover source indices from exact record fingerprints."""
    seed = benchmark["seed"]

    inventory = defaultdict(list)

    for index in range(len(dataset)):
        manifest = build_source_manifest(
            dataset.select([index]),
            "test",
            seed,
        )

        key = (
            manifest["prompt_hashes"][0],
            manifest["record_hashes"][0],
        )

        inventory[key].append(index)

    recovered = []
    used = set()

    expected = zip(
        benchmark["prompt_hashes"],
        benchmark["record_hashes"],
        strict=True,
    )

    for prompt_hash, record_hash in expected:
        key = (prompt_hash, record_hash)

        candidates = [index for index in inventory.get(key, []) if index not in used]

        if not candidates:
            return None

        index = candidates[0]

        recovered.append(index)
        used.add(index)

    return recovered


def recover(benchmark_path):
    """Recover the exact original benchmark records."""
    from datasets import load_dataset

    report = json.loads(benchmark_path.read_text(encoding="utf-8"))

    benchmark = report["evaluation_selection"]

    validate_benchmark(benchmark)

    dataset = load_dataset(
        DATASET_ID,
        split="test",
        revision=DATASET_REVISION,
    )

    indices = benchmark["selected_indices"]
    seed = benchmark["seed"]

    indexed = dataset.add_column(
        "_original_source_index",
        list(range(len(dataset))),
    )

    strategies = [
        ("raw_indices", indexed),
        ("shuffled_indices", indexed.shuffle(seed=seed)),
    ]

    attempts = []
    recovered_indices = None
    successful_strategy = None

    for name, source in strategies:
        selected = source.select(indices)

        manifest = build_source_manifest(
            selected.remove_columns("_original_source_index"),
            "test",
            seed,
        )

        comparison = compare_identity(
            manifest,
            benchmark,
        )

        attempts.append(
            {
                "strategy": name,
                **comparison,
            }
        )

        if comparison["passed"]:
            recovered_indices = list(selected["_original_source_index"])

            successful_strategy = name
            break

    if recovered_indices is None:
        recovered_indices = recover_by_hash(
            dataset,
            benchmark,
        )

        if recovered_indices is not None:
            successful_strategy = "exact_hash_recovery"

    if recovered_indices is None:
        return {
            "schema_version": 1,
            "benchmark_id": benchmark["benchmark_id"],
            "attempts": attempts,
            "status": "recovery_failed",
            "passed": False,
        }

    selected = dataset.select(recovered_indices)

    manifest = build_source_manifest(
        selected,
        "test",
        seed,
    )

    verification = compare_identity(
        manifest,
        benchmark,
    )

    if not verification["passed"]:
        raise RuntimeError("Recovered benchmark identity mismatch")

    return {
        "schema_version": 1,
        "benchmark_id": benchmark["benchmark_id"],
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "source_split": "test",
        "seed": seed,
        "original_selection_fingerprint": benchmark["selection_fingerprint"],
        "successful_strategy": successful_strategy,
        "attempts": attempts,
        "original_indices": indices,
        "recovered_raw_indices": recovered_indices,
        "changed_index_positions": sum(
            first != second
            for first, second in zip(
                indices,
                recovered_indices,
                strict=True,
            )
        ),
        "verification": verification,
        "status": "identity_recovered",
        "passed": True,
    }


def main():
    """Run benchmark recovery."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--benchmark",
        type=Path,
        default=BENCHMARK,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/benchmark-recovery.json"),
    )

    args = parser.parse_args()

    result = recover(args.benchmark)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            result,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = {
        key: value
        for key, value in result.items()
        if key
        not in {
            "original_indices",
            "recovered_raw_indices",
        }
    }

    print(json.dumps(summary, indent=2))

    print("Recovery report:", args.output)
    print("Original benchmark unchanged.")
    print("No GPU resources consumed.")

    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
