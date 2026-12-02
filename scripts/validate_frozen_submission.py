import argparse
import hashlib
import json
import re
from pathlib import Path

from frozen_dpo_dataset import (
    build_experiment_fingerprint,
    load_frozen_selection,
    validate_frozen_notebook,
)
from stage_dpo_experiment import (
    resolve_distribution,
    validate_staged_notebook,
)

from alignlab.data.dpo_selection import verify_selection
from alignlab.evaluation.dpo_sweep import DPOSweep
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/model-registry.json"
SWEEP = ROOT / "configs/dpo-sweep.json"
SOURCE = ROOT / "notebooks/03_dpo_training.ipynb"
RUN_DIR = ROOT / "kaggle/dpo-frozen-run"

NOTEBOOK_NAME = "03_dpo_frozen_experiment.ipynb"

REQUIRED_FILES = {
    NOTEBOOK_NAME,
    "kernel-metadata.json",
    "experiment.json",
    "frozen_selection.json",
}


def load_json(path):
    """Load a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, payload):
    """Write a JSON artifact."""
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path):
    """Calculate the SHA-256 fingerprint of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_equal(actual, expected, name):
    """Reject inconsistent experiment identities."""
    if actual != expected:
        raise ValueError(f"Verification mismatch: {name}")


def validate_authorization(authorized):
    """Require explicit authorization for GPU submission."""
    if authorized is not True:
        raise ValueError("GPU submission was not authorized")


def validate_files(directory):
    """Require all staged experiment artifacts."""
    for name in REQUIRED_FILES:
        path = directory / name

        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or unsafe staged file: {name}")


def validate_metadata(metadata, experiment):
    """Validate the Kaggle kernel configuration."""
    require_equal(
        metadata["id"],
        experiment["kernel_id"],
        "kernel ID",
    )

    require_equal(
        metadata["code_file"],
        NOTEBOOK_NAME,
        "notebook filename",
    )

    require_equal(
        metadata["language"],
        "python",
        "kernel language",
    )

    require_equal(
        metadata["kernel_type"],
        "notebook",
        "kernel type",
    )

    for key in (
        "is_private",
        "enable_gpu",
        "enable_internet",
    ):
        if metadata.get(key) is not True:
            raise ValueError(f"Required kernel setting: {key}")

    require_equal(
        metadata["dataset_sources"],
        [experiment["parent"]["kaggle_dataset"]],
        "Kaggle dataset sources",
    )

    require_equal(
        metadata.get("competition_sources", []),
        [],
        "competition sources",
    )

    require_equal(
        metadata.get("kernel_sources", []),
        [],
        "kernel sources",
    )


def validate_parent_manifests(dataset_inventory, parent_inventory):
    """Authenticate frozen parent manifests against published files."""
    mappings = {
        "parent_training_manifest.json": "manifests/training.json",
        "parent_validation_manifest.json": "manifests/validation.json",
    }

    for frozen_name, parent_name in mappings.items():
        require_equal(
            dataset_inventory[frozen_name],
            parent_inventory[parent_name],
            frozen_name,
        )


def validate_experiment_identity(
    experiment,
    parent_id,
    trial_id,
    parent,
    config,
    inventory,
    frozen,
):
    """Verify the staged experiment against authoritative records."""
    require_equal(
        experiment["schema_version"],
        1,
        "experiment schema",
    )

    require_equal(
        experiment["experiment_type"],
        "frozen_dpo_hyperparameter_trial",
        "experiment type",
    )

    require_equal(
        experiment["parent_id"],
        parent_id,
        "parent ID",
    )

    require_equal(
        experiment["trial_id"],
        trial_id,
        "trial ID",
    )

    require_equal(
        experiment["parent"],
        parent,
        "parent identity",
    )

    require_equal(
        experiment["configuration"],
        config,
        "trial configuration",
    )

    require_equal(
        experiment["parent_file_inventory"],
        inventory,
        "parent file inventory",
    )

    if experiment.get("gpu_submitted") is not False:
        raise ValueError("Experiment already marked as submitted")

    selection = frozen["selection"]
    verify_selection(selection)

    dataset = experiment["dataset_selection"]

    for key in (
        "dataset_id",
        "dataset_revision",
        "source_split",
        "selection_fingerprint",
        "benchmark_id",
        "benchmark_selection_fingerprint",
    ):
        require_equal(
            dataset[key],
            selection[key],
            key,
        )

    for split in ("training", "validation"):
        require_equal(
            dataset[f"{split}_examples"],
            config[f"{split}_examples"],
            f"{split} count",
        )

    require_equal(
        dataset["artifact_inventory"],
        frozen["inventory"],
        "dataset artifact inventory",
    )

    require_equal(
        dataset["contamination_audit"],
        frozen["audit"],
        "contamination audit",
    )

    if frozen["audit"].get("passed") is not True:
        raise ValueError("Contamination audit failed")

    validate_parent_manifests(
        frozen["inventory"],
        inventory,
    )

    expected_fingerprint = build_experiment_fingerprint(
        parent,
        config,
        inventory,
        selection,
    )

    require_equal(
        experiment["experiment_fingerprint"],
        expected_fingerprint,
        "experiment fingerprint",
    )

    expected_kernel = f"hamedhani/alignlab-dpo-{parent_id}-{trial_id}"

    require_equal(
        experiment["kernel_id"],
        expected_kernel,
        "expected Kaggle kernel",
    )

    pattern = (
        rf"dpo-{re.escape(parent_id)}-"
        rf"{re.escape(trial_id)}-[a-zA-Z0-9-]+-[0-9]+"
    )

    if not re.fullmatch(pattern, experiment["run_id"]):
        raise ValueError("Invalid experiment run ID")


def validate_submission(directory, parent_id, trial_id):
    """Perform the complete pre-submission validation."""
    validate_files(directory)

    registry = ModelRegistry.load(REGISTRY)
    sweep = DPOSweep.load(SWEEP)

    sweep.resolve_parent(registry, parent_id)

    config = sweep.get_trial(trial_id)

    parent, inventory = resolve_distribution(
        registry,
        parent_id,
    )

    frozen = load_frozen_selection(
        parent_id,
        parent,
        config,
    )

    experiment = load_json(directory / "experiment.json")
    metadata = load_json(directory / "kernel-metadata.json")
    selection = load_json(directory / "frozen_selection.json")

    require_equal(
        selection,
        frozen["selection"],
        "embedded frozen selection",
    )

    validate_experiment_identity(
        experiment,
        parent_id,
        trial_id,
        parent,
        config,
        inventory,
        frozen,
    )

    validate_metadata(metadata, experiment)

    notebook_path = directory / NOTEBOOK_NAME

    require_equal(
        sha256_file(notebook_path),
        experiment["staged_notebook_sha256"],
        "staged notebook SHA-256",
    )

    require_equal(
        sha256_file(SOURCE),
        experiment["source_notebook_sha256"],
        "source notebook SHA-256",
    )

    notebook = load_json(notebook_path)

    validate_staged_notebook(notebook)
    validate_frozen_notebook(notebook)

    return {
        "schema_version": 1,
        "experiment_type": "frozen_dpo_submission_validation",
        "run_id": experiment["run_id"],
        "parent_id": parent_id,
        "trial_id": trial_id,
        "kernel_id": experiment["kernel_id"],
        "experiment_fingerprint": experiment["experiment_fingerprint"],
        "selection_fingerprint": selection["selection_fingerprint"],
        "notebook_sha256": sha256_file(notebook_path),
        "parent_verified": True,
        "parent_manifests_authenticated": True,
        "dataset_verified": True,
        "contamination_audit_passed": True,
        "notebook_verified": True,
        "metadata_verified": True,
        "gpu_submitted": False,
        "passed": True,
    }


def main():
    """Validate an experiment before GPU submission."""
    parser = argparse.ArgumentParser()

    parser.add_argument("--parent", required=True)
    parser.add_argument("--trial", required=True)

    parser.add_argument(
        "--directory",
        type=Path,
        default=RUN_DIR,
    )

    parser.add_argument(
        "--authorize-gpu",
        action="store_true",
    )

    args = parser.parse_args()

    if args.authorize_gpu:
        validate_authorization(args.authorize_gpu)

    report = validate_submission(
        args.directory,
        args.parent,
        args.trial,
    )

    report["gpu_authorized"] = args.authorize_gpu

    save_json(
        args.directory / "submission_validation.json",
        report,
    )

    print(json.dumps(report, indent=2))
    print("Frozen DPO submission validation passed.")

    if args.authorize_gpu:
        print("GPU submission authorized.")
    else:
        print("Validation only. GPU submission not authorized.")


if __name__ == "__main__":
    main()
