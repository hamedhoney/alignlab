import argparse
import json
import os
from pathlib import Path

from prepare_dpo_dataset import (
    BENCHMARK,
    build_source_manifest,
    download_parent_manifests,
)

from alignlab.data.dpo_selection import (
    DATASET_ID,
    DATASET_REVISION,
    manifest_prompt_hashes,
    validate_benchmark,
)
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/model-registry.json"


def diagnose(parent_id, benchmark_path):
    """Investigate exact prompt overlaps."""
    from datasets import load_dataset

    registry = ModelRegistry.load(REGISTRY)
    parent = registry.export_sft_config(parent_id)

    token = os.environ.get("HF_TOKEN")

    if not token:
        raise RuntimeError("Missing HF_TOKEN")

    parent_manifests = download_parent_manifests(
        parent,
        token,
    )

    report = json.loads(benchmark_path.read_text(encoding="utf-8"))

    benchmark = report["evaluation_selection"]

    validate_benchmark(benchmark)

    dataset = load_dataset(
        DATASET_ID,
        split="test",
        revision=DATASET_REVISION,
    )

    indices = benchmark["selected_indices"]

    training_hashes = manifest_prompt_hashes(parent_manifests["training"]["manifest"])

    validation_hashes = manifest_prompt_hashes(parent_manifests["validation"]["manifest"])

    selected = dataset.select(indices)

    benchmark_manifest = build_source_manifest(
        selected,
        "test",
        benchmark["seed"],
    )

    benchmark_hashes = manifest_prompt_hashes(benchmark_manifest)

    training_overlap = training_hashes & benchmark_hashes
    validation_overlap = validation_hashes & benchmark_hashes

    overlapping_rows = []

    for position, index in enumerate(indices):
        single = build_source_manifest(
            dataset.select([index]),
            "test",
            benchmark["seed"],
        )

        hashes = manifest_prompt_hashes(single)

        for prompt_hash in sorted(hashes):
            in_training = prompt_hash in training_hashes
            in_validation = prompt_hash in validation_hashes

            if not in_training and not in_validation:
                continue

            row = dataset[index]

            overlapping_rows.append(
                {
                    "benchmark_position": position,
                    "source_index": index,
                    "prompt_hash": prompt_hash,
                    "in_sft_training": in_training,
                    "in_sft_validation": in_validation,
                    "prompt": row.get("prompt"),
                    "chosen_messages": row.get("chosen"),
                }
            )

    original_prompt_hashes = benchmark.get("selected_prompt_hashes")

    original_record_hashes = benchmark.get("selected_record_hashes")

    reconstructed_prompts = benchmark_manifest["prompt_hashes"]

    reconstructed_records = benchmark_manifest["record_hashes"]

    diagnostics = {
        "schema_version": 1,
        "parent_id": parent_id,
        "parent_experiment_id": parent["experiment_id"],
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "benchmark_id": benchmark["benchmark_id"],
        "benchmark_selection_fingerprint": benchmark["selection_fingerprint"],
        "benchmark_selection_fields": sorted(benchmark),
        "benchmark_examples": len(selected),
        "parent_training_examples": parent["training_examples"],
        "parent_validation_examples": parent["validation_examples"],
        "training_overlap_count": len(training_overlap),
        "validation_overlap_count": len(validation_overlap),
        "training_overlap_hashes": sorted(training_overlap),
        "validation_overlap_hashes": sorted(validation_overlap),
        "original_prompt_hashes_available": (original_prompt_hashes is not None),
        "original_record_hashes_available": (original_record_hashes is not None),
        "original_prompt_hashes_match": (
            original_prompt_hashes == reconstructed_prompts
            if original_prompt_hashes is not None
            else None
        ),
        "original_record_hashes_match": (
            original_record_hashes == reconstructed_records
            if original_record_hashes is not None
            else None
        ),
        "original_manifest_fingerprint": benchmark.get("evaluation_manifest_fingerprint"),
        "reconstructed_manifest_fingerprint": (benchmark_manifest["manifest_fingerprint"]),
        "overlapping_rows": overlapping_rows,
        "passed": not training_overlap and not validation_overlap,
    }

    return diagnostics


def main():
    """Run contamination diagnostics without modifying datasets."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--parent",
        default="sft-pilot",
    )

    parser.add_argument(
        "--benchmark",
        type=Path,
        default=BENCHMARK,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/contamination-debug.json"),
    )

    args = parser.parse_args()

    diagnostics = diagnose(
        args.parent,
        args.benchmark,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = json.dumps(
        diagnostics,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    args.output.write_text(
        payload + "\n",
        encoding="utf-8",
    )

    print(payload)
    print("Diagnostics saved:", args.output)
    print("No GPU resources consumed.")
    print("No benchmark or model artifacts modified.")


if __name__ == "__main__":
    main()
