"""Authenticate frozen reasoning selections and audit historical prompt exposure."""

import hashlib
from pathlib import Path

from frozen_dpo_dataset import load_frozen_selection
from prepare_grpo_dataset import (
    build_profile,
    fingerprint,
    load_json,
    prepare_records,
    save_json,
    select_pools,
)

from alignlab.data.integrity import from_alpaca, from_preference, normalize_text, verify_manifest
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
GRPO = ROOT / "results/grpo-dataset-selection"
DPO = ROOT / "results/dpo-dataset-selection"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reconstruct(manifest, records):
    """Recover ordered records and authenticate all three hash sequences."""
    require(verify_manifest(manifest), "Invalid historical manifest")
    index = {record.record_hash: record for record in records}
    selected = [index[key] for key in manifest["record_hashes"]]
    require(len(selected) == manifest["num_examples"], "Historical count mismatch")
    require([r.prompt_hash for r in selected] == manifest["prompt_hashes"], "Prompt mismatch")
    responses = [h for r in selected for h in r.response_hashes]
    require(responses == manifest["response_hashes"], "Response mismatch")
    return selected


def prompt_texts(prompt):
    if isinstance(prompt, str):
        return [prompt]
    require(isinstance(prompt, list), "Unsupported historical prompt")
    texts = []
    for message in prompt:
        require(isinstance(message["content"], str), "Unsupported message content")
        if message["role"] == "user":
            texts.append(message["content"])
    require(bool(texts), "Missing historical user prompt")
    return texts + ["\n".join(texts)]


def compare(questions, records):
    texts = {text for r in records for text in prompt_texts(r.prompt)}
    normalized = {normalize_text(text) for text in texts}
    exact = [r["source_index"] for r in questions if r["question"] in texts]
    matches = [r["source_index"] for r in questions if normalize_text(r["question"]) in normalized]
    return {"exact_indices": exact, "normalized_indices": matches, "overlap_count": len(matches)}


def verify_profile(directory, expected):
    inventory = load_json(directory / "artifact_inventory.json")
    files = {"selection.json", "training.json", "validation.json"} | {
        f"manifests/{split}.json" for split in ("training", "validation", "test")
    }
    require(set(inventory) == files, "Unexpected GRPO inventory")
    for name, digest in inventory.items():
        path = directory / name
        require(not path.is_symlink(), "Unexpected symlink")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "GRPO inventory mismatch")
    require(load_json(directory / "selection.json") == expected["selection"], "Selection mismatch")
    for split in ("training", "validation"):
        require(load_json(directory / f"{split}.json") == expected[split], "GRPO records mismatch")
    for split, manifest in expected["manifests"].items():
        require(
            load_json(directory / "manifests" / f"{split}.json") == manifest, "Manifest mismatch"
        )


def main():
    from datasets import load_dataset

    config = load_json(ROOT / "configs/grpo-profiles.json")
    summary = load_json(GRPO / "summary.json")
    dc = config["dataset"]
    lock = load_json(GRPO / "dataset_revision.json")
    revision = lock["revision"]
    require(lock["dataset_id"] == dc["id"], "Dataset identity mismatch")
    require(summary["dataset_revision"] == revision, "Revision mismatch")
    require(len(revision) == 40 and all(c in "0123456789abcdef" for c in revision), "Bad revision")
    data = load_dataset(dc["id"], dc["configuration"], revision=revision)
    train = prepare_records(data[dc["training_split"]], dc["training_split"])
    test = prepare_records(data[dc["test_split"]], dc["test_split"])
    require(len(test) == dc["expected_test_examples"], "Test count mismatch")
    pools = select_pools(
        train, test, dc["training_pool_size"], dc["validation_pool_size"], dc["selection_seed"]
    )
    profiles = {}
    for name, cfg in config["profiles"].items():
        expected = build_profile(name, cfg, pools, test, dc, revision)
        key = expected["selection"]["selection_fingerprint"]
        require(summary["profiles"][name]["selection"] == expected["selection"], "Summary mismatch")
        verify_profile(GRPO / name / key, expected)
        profiles[name] = expected
    registry = ModelRegistry.load(ROOT / "configs/model-registry.json")
    parent = registry.get("sft-research")
    frozen = load_frozen_selection(
        "sft-research", parent, {"training_examples": 2000, "validation_examples": 200, "seed": 42}
    )
    selection = frozen["selection"]
    directory = DPO / "sft-research" / selection["selection_fingerprint"]
    historical = {}
    cache = {}
    for name in ("parent_training", "parent_validation", "training", "validation", "benchmark"):
        manifest = load_json(directory / f"{name}_manifest.json")
        if name.startswith("parent_"):
            split = name.removeprefix("parent_")
            require(
                manifest["manifest_fingerprint"] == parent["datasets"][split]["fingerprint"],
                "SFT registry mismatch",
            )
        key = (manifest["dataset_id"], manifest["revision"], manifest["source_split"])
        if key not in cache:
            source = load_dataset(key[0], revision=key[1], split=key[2])
            convert = from_alpaca if name.startswith("parent_") else from_preference
            cache[key] = [convert(row) for row in source]
        historical[name] = reconstruct(manifest, cache[key])
    audit = load_json(ROOT / "results/dpo-seed-provenance/audit.json")
    require(audit["passed"] is True, "Seed provenance audit failed")
    comparisons = {}
    blockers = []
    for name, profile in profiles.items():
        for split, rows in [
            ("training", profile["training"]),
            ("validation", profile["validation"]),
            ("test", test),
        ]:
            for old, records in historical.items():
                label = f"{name}/{split}/{old}"
                result = compare(rows, records)
                comparisons[label] = result
                if split != "training" and result["overlap_count"]:
                    blockers.append(label)
    report = {
        "schema_version": 1,
        "experiment_type": "grpo_cross_dataset_audit",
        "dataset_revision": revision,
        "dpo_selection": selection["selection_fingerprint"],
        "profiles": {n: p["selection"]["selection_fingerprint"] for n, p in profiles.items()},
        "historical_counts": {n: len(r) for n, r in historical.items()},
        "comparisons": comparisons,
        "blockers": blockers,
        "gpu_submitted": False,
        "scope": "Exact and normalized whole user messages and joined user messages",
        "passed": not blockers,
    }
    report["audit_fingerprint"] = fingerprint(report)
    save_json(ROOT / "results/grpo-provenance/audit.json", report)
    print("Comparisons:", len(comparisons), "Blockers:", blockers)
    require(report["passed"], "Cross-dataset overlap requires review")


if __name__ == "__main__":
    main()
