import argparse
import json
import os
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from alignlab.data.integrity import verify_manifest
from alignlab.provenance import (
    MANIFEST_NAME,
    load_experiment_manifest,
    verify_adapter,
    verify_lineage,
)

ROOT = Path(__file__).resolve().parents[1]


def find_adapter(root: Path) -> Path:
    """Find exactly one final exported adapter."""
    candidates = []

    for config in sorted(root.rglob("adapter_config.json")):
        directory = config.parent

        if any(part.startswith("checkpoint-") for part in directory.parts):
            continue

        # The resolved SFT parent is a reference, not a final export.
        if "verified_sft_parent" in directory.relative_to(root).parts:
            continue

        if not (directory / "adapter_model.safetensors").is_file():
            continue

        candidates.append(directory)

    if len(candidates) != 1:
        raise RuntimeError(f"Expected one final adapter, found {len(candidates)}: {candidates}")

    return candidates[0]


def verify_dataset_manifests(
    adapter_dir: Path,
    experiment: dict,
) -> dict:
    """Verify dataset manifests against recorded fingerprints."""
    manifest_dir = adapter_dir / "manifests"
    expected = experiment["dataset_manifests"]

    required = {"training", "validation"}

    if not required.issubset(expected):
        raise RuntimeError("Missing required dataset fingerprints")

    verified = {}

    for name, expected_hash in expected.items():
        if name not in required:
            raise RuntimeError(f"Unexpected dataset manifest: {name}")

        path = manifest_dir / f"{name}.json"

        if not path.is_file():
            raise FileNotFoundError(path)

        manifest = json.loads(path.read_text(encoding="utf-8"))

        if not verify_manifest(manifest):
            raise RuntimeError(f"Invalid dataset manifest: {name}")

        actual_hash = manifest["manifest_fingerprint"]

        if actual_hash != expected_hash:
            raise RuntimeError(f"Dataset fingerprint mismatch: {name}")

        verified[name] = {
            "fingerprint": actual_hash,
            "num_examples": manifest["num_examples"],
            "dataset_id": manifest["dataset_id"],
            "revision": manifest["revision"],
        }

    from alignlab.data.integrity import compare_manifests

    training = json.loads((manifest_dir / "training.json").read_text(encoding="utf-8"))

    validation = json.loads((manifest_dir / "validation.json").read_text(encoding="utf-8"))

    audit = compare_manifests(training, validation)

    if audit["status"] != "clean_exact_match":
        raise RuntimeError("Training and validation contamination detected")

    return verified


def validate_adapter(
    adapter_dir: Path,
    method: str,
) -> dict:
    """Validate adapter files and recorded training provenance."""
    if not (adapter_dir / MANIFEST_NAME).is_file():
        raise RuntimeError(
            "Experiment manifest missing. Historical adapters cannot be published as verified."
        )

    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))

    if config.get("peft_type") != "LORA":
        raise RuntimeError("Expected a LoRA adapter")

    experiment = load_experiment_manifest(adapter_dir)

    if experiment["method"] != method:
        raise RuntimeError(f"Expected method {method}, found {experiment['method']}")

    revisions = json.loads((ROOT / "configs/model-revisions.json").read_text(encoding="utf-8"))[
        "models"
    ]

    base_model = experiment["base_model"]
    model_id = base_model["id"]

    if model_id not in revisions:
        raise RuntimeError(f"Unknown base model: {model_id}")

    if base_model["revision"] != revisions[model_id]:
        raise RuntimeError("Base model revision mismatch")

    if config.get("base_model_name_or_path") != model_id:
        raise RuntimeError("PEFT base model mismatch")

    integrity = verify_adapter(adapter_dir)

    if not integrity["passed"]:
        raise RuntimeError("Adapter integrity verification failed: " + str(integrity))

    datasets = verify_dataset_manifests(
        adapter_dir,
        experiment,
    )

    return {
        "experiment_id": experiment["experiment_id"],
        "method": method,
        "base_model": base_model,
        "adapter_fingerprint": integrity["actual_fingerprint"],
        "manifest_fingerprint": experiment["manifest_fingerprint"],
        "datasets": datasets,
        "passed": True,
    }


def download_adapter(
    repo_id: str,
    revision: str,
    destination: Path,
    token: str,
) -> Path:
    """Download an immutable Hugging Face model revision."""
    path = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            local_dir=destination,
            token=token,
        )
    )

    # Remove Hugging Face download metadata, not model artifacts.
    import shutil

    cache = path / ".cache" / "huggingface"

    if cache.is_dir():
        shutil.rmtree(cache)

    cache_parent = path / ".cache"

    if cache_parent.is_dir() and not any(cache_parent.iterdir()):
        cache_parent.rmdir()

    # Hub-generated metadata is not part of the exported adapter inventory.
    # Preserve it if the original manifest explicitly records it.
    manifest = load_experiment_manifest(path)
    attributes = path / ".gitattributes"
    if ".gitattributes" not in manifest["adapter"]["files"]:
        if attributes.is_file() and not attributes.is_symlink():
            attributes.unlink()

    return path


def publish_adapter(
    adapter_dir: Path,
    repo_id: str,
    method: str,
    token: str,
    parent_repo: str | None = None,
    parent_revision: str | None = None,
) -> dict:
    """Publish an adapter and verify the immutable remote artifact."""
    local_report = validate_adapter(
        adapter_dir,
        method,
    )

    api = HfApi(token=token)
    lineage = None

    with tempfile.TemporaryDirectory() as temporary:
        temporary_dir = Path(temporary)

        if method == "dpo":
            if not parent_repo or not parent_revision:
                raise RuntimeError(
                    "DPO publishing requires a parent repository and immutable parent revision"
                )

            parent_info = api.model_info(
                parent_repo,
                revision=parent_revision,
            )

            if parent_info.sha != parent_revision:
                raise RuntimeError("Parent revision must be an immutable commit SHA")

            parent_dir = download_adapter(
                parent_repo,
                parent_revision,
                temporary_dir / "parent",
                token,
            )

            validate_adapter(parent_dir, "sft")

            lineage = verify_lineage(
                parent_dir,
                adapter_dir,
            )

            if not lineage["passed"]:
                raise RuntimeError("DPO lineage verification failed: " + str(lineage))

        api.create_repo(
            repo_id=repo_id,
            repo_type="model",
            private=True,
            exist_ok=True,
        )

        repo_info = api.model_info(repo_id)

        if not repo_info.private:
            raise RuntimeError("Refusing to upload to a public repository")

        existing_files = set(
            api.list_repo_files(
                repo_id=repo_id,
                repo_type="model",
            )
        )

        local_files = {
            path.relative_to(adapter_dir).as_posix()
            for path in adapter_dir.rglob("*")
            if path.is_file()
        }

        unexpected = existing_files - local_files - {".gitattributes"}

        if unexpected:
            raise RuntimeError(
                "Remote repository contains unexpected files. "
                f"Review before publishing: {sorted(unexpected)}"
            )

        commit = api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(adapter_dir),
            commit_message=(f"Publish verified {method} adapter {local_report['experiment_id']}"),
        )

        revision = commit.oid

        remote_dir = download_adapter(
            repo_id,
            revision,
            temporary_dir / "published",
            token,
        )

        remote_report = validate_adapter(
            remote_dir,
            method,
        )

        if remote_report != local_report:
            raise RuntimeError("Published adapter does not match local artifact")

    return {
        "schema_version": 1,
        "repository": repo_id,
        "revision": revision,
        "method": method,
        "model_url": (f"https://huggingface.co/{repo_id}/tree/{revision}"),
        "local_verification": local_report,
        "remote_verification": remote_report,
        "lineage": lineage,
        "passed": True,
    }


def main() -> int:
    """Publish an adapter from downloaded Kaggle outputs."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--repo",
        required=True,
    )

    parser.add_argument(
        "--method",
        choices=["sft", "dpo"],
        required=True,
    )

    parser.add_argument("--parent-repo")
    parser.add_argument("--parent-revision")

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/publication_report.json"),
    )

    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")

    if not token:
        raise RuntimeError("Missing HF_TOKEN")

    try:
        adapter_dir = find_adapter(args.source)

        report = publish_adapter(
            adapter_dir=adapter_dir,
            repo_id=args.repo,
            method=args.method,
            token=token,
            parent_repo=args.parent_repo,
            parent_revision=args.parent_revision,
        )

    except Exception as error:
        report = {
            "schema_version": 1,
            "passed": False,
            "error": str(error),
        }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
