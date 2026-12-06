import argparse
import json
import os
import re
import tempfile
from copy import deepcopy
from pathlib import Path

from distribute_verified_sft import (
    download_published_dataset,
    download_source,
    prepare_dataset,
    publish_dataset,
    run_kaggle,
    save_json,
)
from publish_verified_adapter import verify_lineage

from alignlab.registry import ModelRegistry, require_repository

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/model-registry.json"
RESULTS = ROOT / "results/registered-distributions"


def validate_model_id(model_id: str) -> None:
    """Reject unsafe registry identifiers."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", model_id):
        raise ValueError("Invalid model identifier")


def export_adapter_config(registry: ModelRegistry, model_id: str) -> dict:
    """Export a verified adapter and its pinned parent identity."""
    model = registry.get(model_id)
    if model["method"] == "sft":
        return registry.export_sft_config(model_id)
    if model["method"] != "dpo" or model["status"] != "verified":
        raise ValueError("Expected a verified SFT or DPO adapter")
    parent = registry.export_sft_config(model["parent"])
    if model.get("parent_revision") != parent["revision"]:
        raise ValueError("Parent revision mismatch")
    require_repository(model.get("kaggle_dataset"))
    keys = (
        "method",
        "repository",
        "revision",
        "experiment_id",
        "adapter_fingerprint",
        "manifest_fingerprint",
        "kaggle_dataset",
        "training_examples",
        "validation_examples",
        "datasets",
    )
    return {
        "schema_version": 1,
        **{key: deepcopy(model[key]) for key in keys},
        "base_model": registry.base_model(model_id),
        "parent_config": parent,
    }


def validate_distribution(
    report: dict,
    config: dict,
) -> None:
    """Validate a completed distribution report."""
    if report.get("passed") is not True:
        raise ValueError("Distribution verification failed")

    if report.get("published") is not True:
        raise ValueError("Adapter was not published")

    if report.get("dry_run") is not False:
        raise ValueError("Cannot register a dry run")

    if report["source_repository"] != config["repository"]:
        raise ValueError("Source repository mismatch")

    if report["source_revision"] != config["revision"]:
        raise ValueError("Source revision mismatch")

    if report["destination_dataset"] != config["kaggle_dataset"]:
        raise ValueError("Destination dataset mismatch")

    source = report["source_verification"]
    destination = report["destination_verification"]

    if source != destination:
        raise ValueError("Source and destination verification differ")

    if destination.get("passed") is not True:
        raise ValueError("Destination verification failed")

    for key in (
        "experiment_id",
        "method",
        "adapter_fingerprint",
        "manifest_fingerprint",
        "base_model",
    ):
        if destination[key] != config[key]:
            raise ValueError(f"Adapter identity mismatch: {key}")

    for split in ("training", "validation"):
        actual = destination["datasets"][split]["num_examples"]
        expected = config[f"{split}_examples"]

        if actual != expected:
            raise ValueError(f"Dataset size mismatch: {split}")

    if config["method"] == "dpo":
        if destination["datasets"] != config["datasets"]:
            raise ValueError("Dataset identity mismatch")
        lineage = report["lineage"]
        if lineage.get("passed") is not True:
            raise ValueError("Lineage verification failed")
        if lineage.get("parent_experiment") != config["parent_config"]["experiment_id"]:
            raise ValueError("Parent experiment mismatch")
        if lineage.get("child_experiment") != config["experiment_id"]:
            raise ValueError("Child experiment mismatch")

    inventory = report["file_inventory"]

    if not inventory or len(inventory) != report["file_count"]:
        raise ValueError("Invalid file inventory")

    for digest in inventory.values():
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("Invalid file fingerprint")


def register_distribution(
    registry: ModelRegistry,
    model_id: str,
    report: dict,
    report_path: str,
) -> ModelRegistry:
    """Register a verified distribution without changing model identity."""
    config = export_adapter_config(registry, model_id)

    validate_distribution(report, config)

    payload = deepcopy(registry.payload)
    model = payload["models"][model_id]

    model["distribution_verified"] = True
    model["distribution_report"] = report_path
    model["distributed_file_count"] = report["file_count"]

    version = report.get("kaggle_dataset_version")

    if version is not None:
        if type(version) is not int or version <= 0:
            raise ValueError("Invalid Kaggle dataset version")

        model["kaggle_dataset_version"] = version

    return ModelRegistry(payload)


def create_dataset(
    directory: Path,
    config: dict,
) -> str:
    """Create a private Kaggle dataset."""
    print("Creating private dataset:", config["kaggle_dataset"])

    return run_kaggle(
        "datasets",
        "create",
        "-p",
        str(directory),
        "--dir-mode",
        "zip",
    )


def distribute_registered(
    config: dict,
    model_id: str,
    token: str,
    mode: str,
    dry_run: bool,
) -> dict:
    """Distribute an immutable registered adapter."""
    with tempfile.TemporaryDirectory() as temporary:
        workspace = Path(temporary)

        source, source_report = download_source(
            config,
            workspace / "huggingface",
            token,
        )

        dataset_dir = workspace / "dataset"

        inventory = prepare_dataset(
            source,
            dataset_dir,
            config,
        )

        report = {
            "schema_version": 1,
            "experiment_type": f"registered_{config['method']}_distribution",
            "model_id": model_id,
            "source_repository": config["repository"],
            "source_revision": config["revision"],
            "destination_dataset": config["kaggle_dataset"],
            "source_verification": source_report,
            "file_inventory": inventory,
            "file_count": len(inventory),
            "publication_mode": mode,
            "dry_run": dry_run,
            "published": False,
            "passed": False,
        }

        if config["method"] == "dpo":
            parent, _ = download_source(config["parent_config"], workspace / "parent", token)
            lineage = verify_lineage(parent, source)
            if lineage.get("passed") is not True:
                raise RuntimeError("DPO lineage verification failed")
            report["lineage"] = lineage

        if dry_run:
            report["status"] = "dry_run_verified"
            report["passed"] = True
            return report

        if mode == "create":
            publication_output = create_dataset(
                dataset_dir,
                config,
            )

        elif mode == "version":
            publication_output = publish_dataset(
                dataset_dir,
                config,
            )

        else:
            raise ValueError(f"Unsupported publication mode: {mode}")

        _, destination_report = download_published_dataset(
            config,
            workspace / "downloaded",
            inventory,
        )

        if source_report != destination_report:
            raise RuntimeError("Destination verification differs from source")

        report.update(
            {
                "publication_output": publication_output,
                "destination_verification": destination_report,
                "status": "verified_distribution",
                "published": True,
                "passed": True,
                "kaggle_dataset_version": None,
            }
        )

        validate_distribution(report, config)

        return report


def main() -> int:
    """Distribute a selected registered SFT adapter."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
    )

    parser.add_argument(
        "--registry",
        type=Path,
        default=REGISTRY,
    )

    parser.add_argument(
        "--mode",
        choices=("create", "version"),
        default="create",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    validate_model_id(args.model)

    run = os.environ.get("GITHUB_RUN_ID", "local")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")

    if not re.fullmatch(r"[a-zA-Z0-9-]+", run):
        raise ValueError("Invalid run identifier")

    if not attempt.isdigit():
        raise ValueError("Invalid run attempt")

    destination = RESULTS / args.model / f"distribution-{run}-{attempt}"

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = destination / "distribution_report.json"

    try:
        registry = ModelRegistry.load(args.registry)

        config = export_adapter_config(registry, args.model)

        model = registry.get(args.model)

        if model.get("distribution_verified") and not args.dry_run:
            raise RuntimeError("Model already has a verified distribution")

        token = os.environ.get("HF_TOKEN")

        if not token:
            raise RuntimeError("Missing HF_TOKEN")

        if not args.dry_run and not os.environ.get("KAGGLE_API_TOKEN"):
            raise RuntimeError("Missing KAGGLE_API_TOKEN")

        save_json(
            destination / "adapter_config.json",
            config,
        )

        report = distribute_registered(
            config=config,
            model_id=args.model,
            token=token,
            mode=args.mode,
            dry_run=args.dry_run,
        )

        save_json(report_path, report)

        if not args.dry_run:
            updated = register_distribution(
                registry,
                args.model,
                report,
                report_path.relative_to(ROOT).as_posix(),
            )

            updated.save(args.registry)

            pointer = {
                "schema_version": 1,
                "model_id": args.model,
                "report_path": report_path.relative_to(ROOT).as_posix(),
                "source_revision": config["revision"],
                "adapter_fingerprint": config["adapter_fingerprint"],
                "destination_dataset": config["kaggle_dataset"],
                "passed": True,
            }

            save_json(
                RESULTS / args.model / "latest.json",
                pointer,
            )

        print(json.dumps(report, indent=2))

        return 0

    except Exception as error:
        failure = {
            "schema_version": 1,
            "model_id": args.model,
            "status": "failed",
            "error": str(error),
            "passed": False,
        }

        save_json(
            destination / "failure.json",
            failure,
        )

        print(json.dumps(failure, indent=2))

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
