"""Register pinned DPO adapters after remote and dataset verification."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from publish_verified_adapter import download_adapter, validate_adapter

from alignlab.provenance import verify_lineage
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
REVISIONS = {
    42: "c8fa2fd1fb7b02e4eda8762c23972663991daab0",
    123: "fd0442cc4dc49cc7b38d9520d590fc83c383b6fe",
    456: "1094f330eaeedf7858f947456441c92041549f14",
}
FINGERPRINTS = {
    42: "31621bbe138cb2484535a3a56117a576af515d9396a518d01ddda6cc0b071c09",
    123: "dac7504cd5ac4dee2834d1a24cfdc1c90f92fe8ba139620aa17454bb2d1d3f5d",
    456: "a6dc6a21751f20a1e5176e93ccd724785ce6454d655c01c1ec38a5190c9f89f0",
}


def ordered_hashes(manifest):
    """Extract ordered content identity, excluding seed metadata."""
    return {key: manifest[key] for key in ("prompt_hashes", "record_hashes", "response_hashes")}


def main():
    """Verify all adapters before committing any registry changes."""
    path = ROOT / "configs/model-registry.json"
    registry = ModelRegistry.load(path)
    parent = registry.get("sft-research")
    token = os.environ["HF_TOKEN"]
    contents = {}
    with TemporaryDirectory() as temp:
        parent_dir = download_adapter(
            parent["repository"], parent["revision"], Path(temp) / "parent", token
        )
        parent_verified = validate_adapter(parent_dir, "sft")
        if parent_verified["adapter_fingerprint"] != parent["adapter_fingerprint"]:
            raise ValueError("Parent fingerprint mismatch")
        for seed, revision in REVISIONS.items():
            repo = f"hamedready/alignlab-qwen3-1.7b-dpo-research-seed-{seed}"
            adapter = download_adapter(repo, revision, Path(temp) / str(seed), token)
            verified = validate_adapter(adapter, "dpo")
            if verified["adapter_fingerprint"] != FINGERPRINTS[seed]:
                raise ValueError("Published adapter fingerprint mismatch")
            if verified["base_model"] != registry.base_model("sft-research"):
                raise ValueError("Base model mismatch")
            if not verify_lineage(parent_dir, adapter)["passed"]:
                raise ValueError("Lineage verification failed")
            contents[seed] = {}
            for split, count in (("training", 2000), ("validation", 200)):
                manifest = json.loads((adapter / "manifests" / f"{split}.json").read_text())
                if manifest["num_examples"] != count:
                    raise ValueError("Dataset size mismatch")
                contents[seed][split] = ordered_hashes(manifest)
            model_id = f"dpo-research-seed-{seed}"
            record = {
                "method": "dpo",
                "status": "verified",
                "parent": "sft-research",
                "seed": seed,
                "training_examples": 2000,
                "validation_examples": 200,
                "optimizer_steps": 200,
                "repository": repo,
                "revision": revision,
                "experiment_id": verified["experiment_id"],
                "adapter_fingerprint": verified["adapter_fingerprint"],
                "manifest_fingerprint": verified["manifest_fingerprint"],
                "datasets": verified["datasets"],
                "parent_revision": parent["revision"],
                "distribution_verified": False,
                "kaggle_dataset": f"hamedhani/alignlab-dpo-research-seed-{seed}-adapter",
            }
            if model_id in registry.models:
                old = registry.get(model_id)
                for key, value in record.items():
                    if key != "distribution_verified" and old.get(key) != value:
                        raise ValueError(f"Cannot replace verified identity: {key}")
            else:
                registry.models[model_id] = record
    audit = {
        str(seed): {
            split: {key: values == contents[42][split][key] for key, values in hashes.items()}
            for split, hashes in splits.items()
        }
        for seed, splits in contents.items()
    }
    passed = all(
        value
        for splits in audit.values()
        for hashes in splits.values()
        for value in hashes.values()
    )
    report = {"schema_version": 1, "ordered_content_matches": audit, "passed": passed}
    output = ROOT / "results/dpo-seed-provenance/audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise RuntimeError("Ordered dataset content differs; investigate before registration")
    registry.save(path)


if __name__ == "__main__":
    main()
