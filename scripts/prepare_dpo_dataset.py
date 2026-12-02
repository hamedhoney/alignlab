import argparse
import hashlib
import json
import os
from pathlib import Path

from alignlab.data.dpo_selection import (
    DATASET_ID,
    DATASET_REVISION,
    build_selection,
    manifest_prompt_hashes,
    manifest_record_hashes,
    validate_benchmark,
    verify_selection,
)
from alignlab.data.integrity import (
    build_manifest,
    from_preference,
    verify_manifest,
)
from alignlab.data.preference_conversion import convert
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]

REGISTRY = ROOT / "configs/model-registry.json"

BENCHMARK = (
    ROOT / "results/three-way" / "evaluation-46555343208-attempt-1" / "three_way_comparison.json"
)

RESULTS = ROOT / "results/dpo-dataset-selection"


def load_json(path):
    """Read a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, payload):
    """Write a JSON artifact."""
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path):
    """Fingerprint a downloaded artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_parent_manifests(parent, token):
    """Download manifests from an immutable SFT revision."""
    from huggingface_hub import hf_hub_download

    manifests = {}

    for split in ("training", "validation"):
        filename = f"manifests/{split}.json"

        path = Path(
            hf_hub_download(
                repo_id=parent["repository"],
                revision=parent["revision"],
                filename=filename,
                token=token,
            )
        )

        manifest = load_json(path)

        if not verify_manifest(manifest):
            raise RuntimeError(f"Parent manifest verification failed: {split}")

        expected_count = parent[f"{split}_examples"]

        if manifest["num_examples"] != expected_count:
            raise RuntimeError(f"Parent dataset size mismatch: {split}")

        manifests[split] = {
            "manifest": manifest,
            "sha256": sha256_file(path),
        }

    return manifests


def build_source_manifest(dataset, split, seed):
    """Build a manifest using the existing provenance implementation."""
    records = [from_preference(row) for row in dataset]

    manifest = build_manifest(
        records,
        DATASET_ID,
        split,
        DATASET_REVISION,
        seed,
        f"dpo_selection_{split}",
    )

    if not verify_manifest(manifest):
        raise RuntimeError("Source manifest verification failed")

    return manifest


def build_candidates(dataset, manifest):
    """Associate source indices with existing provenance hashes."""
    prompts = manifest["prompt_hashes"]
    records = manifest["record_hashes"]

    if len(prompts) != len(dataset):
        raise RuntimeError("Prompt hashes are not aligned with dataset rows")

    if len(records) != len(dataset):
        raise RuntimeError("Record hashes are not aligned with dataset rows")

    return [
        {
            "index": index,
            "prompt_hash": prompt,
            "record_hash": record,
        }
        for index, (prompt, record) in enumerate(zip(prompts, records, strict=True))
    ]


def verify_candidate_alignment(dataset, candidates, seed):
    """Check row-to-fingerprint alignment before selecting records."""
    if not candidates:
        raise RuntimeError("Empty candidate dataset")

    positions = sorted(
        {
            0,
            len(candidates) // 4,
            len(candidates) // 2,
            len(candidates) - 1,
        }
    )

    for position in positions:
        single = build_source_manifest(
            dataset.select([position]),
            "train",
            seed,
        )

        candidate = candidates[position]

        if single["prompt_hashes"] != [candidate["prompt_hash"]]:
            raise RuntimeError("Prompt fingerprint alignment failed")

        if single["record_hashes"] != [candidate["record_hash"]]:
            raise RuntimeError("Record fingerprint alignment failed")


def eligible_candidates(dataset, candidates, seed):
    """Keep original indices and require conversion to preserve provenance."""
    eligible = []
    converted = []
    for candidate in candidates:
        row = convert(dataset[candidate["index"]])
        if row["valid"]:
            eligible.append(candidate)
            converted.append(from_preference(row))

    if not eligible:
        raise RuntimeError("No convertible preference records")

    manifest = build_manifest(
        converted, DATASET_ID, "train", DATASET_REVISION, seed, "conversion_preflight"
    )
    if not verify_manifest(manifest):
        raise RuntimeError("Conversion preflight manifest verification failed")

    result = [
        candidate
        for candidate, prompt, record in zip(
            eligible, manifest["prompt_hashes"], manifest["record_hashes"], strict=True
        )
        if candidate["prompt_hash"] == prompt and candidate["record_hash"] == record
    ]
    print("Invalid conversation records:", len(candidates) - len(eligible))
    print("Conversion identity mismatches:", len(eligible) - len(result))
    print("Eligible preference records:", len(result))
    return result


def verify_selected_rows(dataset, selection, seed):
    """Rebuild the selected manifest and verify every selected row."""
    indices = [candidate["index"] for candidate in selection["selected"]]

    selected = dataset.select(indices)

    manifest = build_source_manifest(
        selected,
        "train",
        seed,
    )

    for field in ("prompt_hash", "record_hash"):
        expected = [candidate[field] for candidate in selection["selected"]]

        actual = manifest[f"{field}es"]

        if actual != expected:
            raise RuntimeError(f"Selected dataset fingerprint mismatch: {field}")

    return manifest


def prepare(parent_id, benchmark_path, training_count, validation_count, seed):
    """Prepare and verify a frozen preference dataset."""
    from datasets import load_dataset

    registry = ModelRegistry.load(REGISTRY)

    parent = registry.export_sft_config(parent_id)

    registered = registry.get(parent_id)

    if registered.get("distribution_verified") is not True:
        raise RuntimeError("Parent distribution is not verified")

    token = os.environ.get("HF_TOKEN")

    if not token:
        raise RuntimeError("Missing HF_TOKEN")

    benchmark_report = load_json(benchmark_path)

    benchmark = benchmark_report["evaluation_selection"]

    validate_benchmark(benchmark)

    parent_manifests = download_parent_manifests(
        parent,
        token,
    )

    train_source = load_dataset(
        DATASET_ID,
        split="train",
        revision=DATASET_REVISION,
    )

    test_source = load_dataset(
        DATASET_ID,
        split="test",
        revision=DATASET_REVISION,
    )

    # ALIGNLAB_BENCHMARK_IDENTITY_V1
    benchmark_rows = test_source.shuffle(seed=benchmark["seed"]).select(
        benchmark["selected_indices"]
    )

    benchmark_manifest = build_source_manifest(
        benchmark_rows,
        "test",
        seed,
    )

    if len(benchmark_rows) != benchmark["selected_count"]:
        raise RuntimeError("Benchmark example count mismatch")

    for field in ("prompt_hashes", "record_hashes"):
        expected = benchmark[field]
        actual = benchmark_manifest[field]

        if actual != expected:
            raise RuntimeError(f"Benchmark identity mismatch: {field}")

    print("Benchmark identity verified.")
    print("Ordered prompt fingerprints: matched")
    print("Ordered record fingerprints: matched")
    print("Benchmark examples:", len(benchmark_rows))

    source_manifest = build_source_manifest(
        train_source,
        "train",
        seed,
    )

    candidates = build_candidates(
        train_source,
        source_manifest,
    )

    verify_candidate_alignment(
        train_source,
        candidates,
        seed,
    )

    candidates = eligible_candidates(train_source, candidates, seed)

    parent_identity = {
        "model_id": parent_id,
        "experiment_id": parent["experiment_id"],
        "repository": parent["repository"],
        "revision": parent["revision"],
        "adapter_fingerprint": parent["adapter_fingerprint"],
        "manifest_fingerprint": parent["manifest_fingerprint"],
        "training_manifest_sha256": parent_manifests["training"]["sha256"],
        "validation_manifest_sha256": parent_manifests["validation"]["sha256"],
    }

    selection = build_selection(
        candidates=candidates,
        benchmark_prompts=manifest_prompt_hashes(benchmark_manifest),
        benchmark_records=manifest_record_hashes(benchmark_manifest),
        parent_training_prompts=manifest_prompt_hashes(parent_manifests["training"]["manifest"]),
        parent_validation_prompts=manifest_prompt_hashes(
            parent_manifests["validation"]["manifest"]
        ),
        parent_identity=parent_identity,
        training_count=training_count,
        validation_count=validation_count,
        seed=seed,
    )

    verify_selection(selection)

    training_manifest = verify_selected_rows(
        train_source,
        selection["training"],
        seed,
    )

    validation_manifest = verify_selected_rows(
        train_source,
        selection["validation"],
        seed,
    )

    fingerprint = selection["selection_fingerprint"]

    destination = RESULTS / parent_id / fingerprint

    destination.mkdir(parents=True, exist_ok=True)

    artifacts = {
        "selection.json": selection,
        "training_manifest.json": training_manifest,
        "validation_manifest.json": validation_manifest,
        "benchmark_manifest.json": benchmark_manifest,
        "parent_training_manifest.json": (parent_manifests["training"]["manifest"]),
        "parent_validation_manifest.json": (parent_manifests["validation"]["manifest"]),
    }

    for name, payload in artifacts.items():
        path = destination / name

        if path.exists():
            if load_json(path) != payload:
                raise RuntimeError(f"Existing artifact differs: {name}")
        else:
            save_json(path, payload)

    inventory = {name: sha256_file(destination / name) for name in sorted(artifacts)}

    save_json(
        destination / "artifact_inventory.json",
        inventory,
    )

    pointer = {
        "schema_version": 1,
        "parent_id": parent_id,
        "selection_fingerprint": fingerprint,
        "selection_path": (destination / "selection.json").relative_to(ROOT).as_posix(),
        "training_examples": training_count,
        "validation_examples": validation_count,
        "passed": True,
    }

    save_json(
        RESULTS / parent_id / "latest.json",
        pointer,
    )

    print("Parent:", parent_id)
    print("Training examples:", training_count)
    print("Validation examples:", validation_count)
    print("Benchmark examples:", len(benchmark_rows))
    print("Selection fingerprint:", fingerprint)

    for audit in selection["audits"]:
        print(f"PASS: {audit['comparison']} ({audit['overlap_count']} overlaps)")

    print("Dataset selection passed.")
    print("No GPU resources consumed.")


def main():
    """Prepare a verified DPO dataset."""
    parser = argparse.ArgumentParser()

    parser.add_argument("--parent", required=True)

    parser.add_argument(
        "--benchmark",
        type=Path,
        default=BENCHMARK,
    )

    parser.add_argument(
        "--training-count",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--validation-count",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    prepare(
        args.parent,
        args.benchmark,
        args.training_count,
        args.validation_count,
        args.seed,
    )


if __name__ == "__main__":
    main()
