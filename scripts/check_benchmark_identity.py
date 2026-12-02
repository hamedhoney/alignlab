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


def compare_hashes(original, reconstructed):
    """Compare ordered fingerprints and fingerprint membership."""
    original_set = set(original)
    reconstructed_set = set(reconstructed)

    return {
        "original_count": len(original),
        "reconstructed_count": len(reconstructed),
        "ordered_match": original == reconstructed,
        "membership_match": original_set == reconstructed_set,
        "original_only_count": len(original_set - reconstructed_set),
        "reconstructed_only_count": len(reconstructed_set - original_set),
        "original_only": sorted(original_set - reconstructed_set),
        "reconstructed_only": sorted(reconstructed_set - original_set),
    }


def investigate(parent_id, benchmark_path):
    """Compare original and reconstructed contamination results."""
    from datasets import load_dataset

    registry = ModelRegistry.load(REGISTRY)
    parent = registry.export_sft_config(parent_id)

    token = os.environ.get("HF_TOKEN")

    if not token:
        raise RuntimeError("Missing HF_TOKEN")

    report = json.loads(benchmark_path.read_text(encoding="utf-8"))

    benchmark = report["evaluation_selection"]

    validate_benchmark(benchmark)

    original_prompts = benchmark["prompt_hashes"]
    original_records = benchmark["record_hashes"]

    if len(original_prompts) != 500:
        raise RuntimeError("Invalid original prompt count")

    if len(original_records) != 500:
        raise RuntimeError("Invalid original record count")

    parent_manifests = download_parent_manifests(
        parent,
        token,
    )

    parent_training = manifest_prompt_hashes(parent_manifests["training"]["manifest"])

    parent_validation = manifest_prompt_hashes(parent_manifests["validation"]["manifest"])

    dataset = load_dataset(
        DATASET_ID,
        split="test",
        revision=DATASET_REVISION,
    )

    indices = benchmark["selected_indices"]

    selected = dataset.select(indices)

    reconstructed = build_source_manifest(
        selected,
        "test",
        benchmark["seed"],
    )

    reconstructed_prompts = reconstructed["prompt_hashes"]
    reconstructed_records = reconstructed["record_hashes"]

    prompt_comparison = compare_hashes(
        original_prompts,
        reconstructed_prompts,
    )

    record_comparison = compare_hashes(
        original_records,
        reconstructed_records,
    )

    original_training_overlap = set(original_prompts) & parent_training

    reconstructed_training_overlap = set(reconstructed_prompts) & parent_training

    original_validation_overlap = set(original_prompts) & parent_validation

    reconstructed_validation_overlap = set(reconstructed_prompts) & parent_validation

    overlapping_rows = []

    for position, index in enumerate(indices):
        single = build_source_manifest(
            dataset.select([index]),
            "test",
            benchmark["seed"],
        )

        hashes = manifest_prompt_hashes(single)

        overlap = hashes & (parent_training | parent_validation)

        if not overlap:
            continue

        overlapping_rows.append(
            {
                "benchmark_position": position,
                "source_index": index,
                "reconstructed_prompt_hashes": sorted(hashes),
                "overlapping_hashes": sorted(overlap),
                "original_prompt_hash_at_position": (original_prompts[position]),
                "original_record_hash_at_position": (original_records[position]),
                "prompt": dataset[index].get("prompt"),
            }
        )

    identity_matches = prompt_comparison["ordered_match"] and record_comparison["ordered_match"]

    if not identity_matches:
        diagnosis = "benchmark_identity_mismatch"

    elif original_training_overlap or original_validation_overlap:
        diagnosis = "confirmed_parent_contamination"

    else:
        diagnosis = "clean_exact_match"

    return {
        "schema_version": 1,
        "parent_id": parent_id,
        "parent_experiment_id": parent["experiment_id"],
        "benchmark_id": benchmark["benchmark_id"],
        "dataset_revision": DATASET_REVISION,
        "prompt_comparison": prompt_comparison,
        "record_comparison": record_comparison,
        "original_training_overlap_count": len(original_training_overlap),
        "reconstructed_training_overlap_count": len(reconstructed_training_overlap),
        "original_validation_overlap_count": len(original_validation_overlap),
        "reconstructed_validation_overlap_count": len(reconstructed_validation_overlap),
        "original_training_overlap_hashes": sorted(original_training_overlap),
        "reconstructed_training_overlap_hashes": sorted(reconstructed_training_overlap),
        "overlapping_rows": overlapping_rows,
        "diagnosis": diagnosis,
        "passed": diagnosis == "clean_exact_match",
    }


def main():
    """Run benchmark identity diagnostics."""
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
        default=Path("artifacts/benchmark-identity.json"),
    )

    args = parser.parse_args()

    result = investigate(
        args.parent,
        args.benchmark,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    args.output.write_text(
        payload + "\n",
        encoding="utf-8",
    )

    print(payload)
    print("Diagnosis:", result["diagnosis"])
    print("No GPU resources consumed.")
    print("No benchmark modifications performed.")


if __name__ == "__main__":
    main()
