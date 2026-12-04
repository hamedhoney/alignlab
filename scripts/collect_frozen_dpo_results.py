import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from analyze_dpo_experiment import analyze

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/dpo-experiments"

PARENTS = {
    "sft-smoke",
    "sft-pilot",
    "sft-research",
}

TRIALS = {
    "baseline",
    "lr-medium",
    "lr-high",
    "beta-low",
    "beta-medium",
    "beta-high",
}


def load_json(path):
    """Load a structured JSON artifact."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))

    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")

    return payload


def save_json(path, payload):
    """Save a structured JSON artifact."""
    Path(path).write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def sha256_file(path):
    """Calculate an artifact SHA-256 fingerprint."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def require_equal(actual, expected, name):
    """Reject inconsistent experiment identities."""
    if actual != expected:
        raise ValueError(f"Identity mismatch: {name}")


def require_passed(payload, name):
    """Require a successful verification report."""
    if payload.get("passed") is not True:
        raise ValueError(f"Verification failed: {name}")


def validate_inputs(parent, trial, run, attempt):
    """Validate experiment collection identifiers."""
    if parent not in PARENTS:
        raise ValueError("Unsupported SFT parent")

    if trial not in TRIALS:
        raise ValueError("Unsupported DPO trial")

    for value in (run, attempt):
        if not re.fullmatch(r"[1-9][0-9]*", value):
            raise ValueError("Invalid GitHub run identifier")

    return f"dpo-{parent}-{trial}-{run}-{attempt}"


def find_unique(source, filename, run_id=None):
    """Find a unique artifact, rejecting conflicting copies."""
    matches = []

    for path in sorted(Path(source).rglob(filename)):
        if not path.is_file() or path.is_symlink():
            continue

        if run_id is not None:
            payload = load_json(path)

            if payload.get("run_id") != run_id:
                continue

        matches.append(path)

    if not matches:
        raise FileNotFoundError(f"Missing artifact: {filename}")

    fingerprints = {sha256_file(path) for path in matches}

    if len(fingerprints) != 1:
        raise RuntimeError(f"Conflicting copies of artifact: {filename}")

    return matches[0]


def validate_submission(
    experiment,
    validation,
    receipt,
    parent,
    trial,
    run,
    attempt,
):
    """Verify the original authorized GPU submission."""
    expected_run = validate_inputs(
        parent,
        trial,
        run,
        attempt,
    )

    expected_kernel = f"hamedhani/alignlab-dpo-{parent}-{trial}"

    require_equal(
        experiment["experiment_type"],
        "frozen_dpo_hyperparameter_trial",
        "experiment type",
    )

    require_equal(
        validation["experiment_type"],
        "frozen_dpo_submission_validation",
        "validation type",
    )

    require_equal(
        receipt["experiment_type"],
        "frozen_dpo_submission",
        "receipt type",
    )

    for payload in (
        experiment,
        validation,
        receipt,
    ):
        require_equal(
            payload["schema_version"],
            1,
            "schema version",
        )

        require_equal(
            payload["run_id"],
            expected_run,
            "run ID",
        )

        require_equal(
            payload["parent_id"],
            parent,
            "parent ID",
        )

        require_equal(
            payload["trial_id"],
            trial,
            "trial ID",
        )

        require_equal(
            payload["kernel_id"],
            expected_kernel,
            "Kaggle kernel",
        )

        require_equal(
            payload["experiment_fingerprint"],
            experiment["experiment_fingerprint"],
            "experiment fingerprint",
        )

    require_passed(
        validation,
        "submission validation",
    )

    for field in (
        "parent_verified",
        "parent_manifests_authenticated",
        "dataset_verified",
        "contamination_audit_passed",
        "notebook_verified",
        "metadata_verified",
        "gpu_authorized",
    ):
        if validation.get(field) is not True:
            raise ValueError(f"Submission validation failed: {field}")

    if receipt.get("gpu_submitted") is not True:
        raise ValueError("GPU submission not confirmed")

    require_equal(
        str(receipt["github_run_id"]),
        run,
        "GitHub run ID",
    )

    require_equal(
        str(receipt["github_run_attempt"]),
        attempt,
        "GitHub attempt",
    )

    selection = experiment["dataset_selection"]

    require_passed(
        selection["contamination_audit"],
        "contamination audit",
    )

    for payload in (validation, receipt):
        require_equal(
            payload["selection_fingerprint"],
            selection["selection_fingerprint"],
            "dataset selection fingerprint",
        )

        require_equal(
            payload["notebook_sha256"],
            experiment["staged_notebook_sha256"],
            "notebook fingerprint",
        )

    return expected_run


def build_inventory(directory):
    """Fingerprint every collected result artifact."""
    return {
        path.name: sha256_file(path)
        for path in sorted(directory.iterdir())
        if path.is_file() and path.name != "artifact_inventory.json"
    }


def verify_existing(destination, staged):
    """Reject replacement of an existing immutable result."""
    existing = load_json(destination / "artifact_inventory.json")

    actual = build_inventory(destination)

    require_equal(
        actual,
        existing,
        "existing result inventory",
    )

    expected = build_inventory(staged)

    require_equal(
        actual,
        expected,
        "existing result identity",
    )


def collect(
    source,
    original,
    submission,
    parent,
    trial,
    run,
    attempt,
    results=RESULTS,
):
    """Collect a completed experiment without GPU execution."""
    run_id = validate_inputs(
        parent,
        trial,
        run,
        attempt,
    )

    experiment_path = find_unique(
        original,
        "experiment.json",
        run_id,
    )

    validation_path = find_unique(
        original,
        "submission_validation.json",
        run_id,
    )

    receipt_path = find_unique(
        submission,
        "submission_receipt.json",
        run_id,
    )

    experiment = load_json(experiment_path)
    validation = load_json(validation_path)
    receipt = load_json(receipt_path)

    validate_submission(
        experiment,
        validation,
        receipt,
        parent,
        trial,
        run,
        attempt,
    )

    report_path = find_unique(
        source,
        "dpo_experiment_report.json",
        run_id,
    )

    report = load_json(report_path)

    require_passed(
        report,
        "DPO training report",
    )

    destination = Path(results) / parent / trial / run_id

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="dpo-collection-",
        dir=destination.parent,
    ) as temporary:
        staged = Path(temporary)

        artifacts = {
            "experiment.json": experiment_path,
            "submission_validation.json": validation_path,
            "submission_receipt.json": receipt_path,
            "dpo_experiment_report.json": report_path,
        }

        for name, path in artifacts.items():
            shutil.copy2(
                path,
                staged / name,
            )

        diagnostics = analyze(
            staged / "experiment.json",
            staged / "dpo_experiment_report.json",
            staged,
        )

        require_passed(
            diagnostics,
            "DPO diagnostics",
        )

        collection = {
            "schema_version": 1,
            "experiment_type": "frozen_dpo_collection",
            "run_id": run_id,
            "parent_id": parent,
            "trial_id": trial,
            "kernel_id": receipt["kernel_id"],
            "experiment_fingerprint": experiment["experiment_fingerprint"],
            "selection_fingerprint": experiment["dataset_selection"]["selection_fingerprint"],
            "notebook_sha256": experiment["staged_notebook_sha256"],
            "github_run_id": run,
            "github_run_attempt": attempt,
            "gpu_submitted": True,
            "training_completed": True,
            "runtime_verified": True,
            "optimizer_steps": report["global_step"],
            "reward_accuracy": diagnostics["validation"]["reward_accuracy"],
            "reward_margin": diagnostics["validation"]["reward_margin"],
            "runtime_seconds": diagnostics["efficiency"]["runtime_seconds"],
            "passed": True,
        }

        save_json(
            staged / "collection_report.json",
            collection,
        )

        inventory = build_inventory(staged)

        save_json(
            staged / "artifact_inventory.json",
            inventory,
        )

        if destination.exists():
            verify_existing(
                destination,
                staged,
            )

            print("Identical results already collected.")

        else:
            shutil.copytree(
                staged,
                destination,
            )

    print(
        json.dumps(
            collection,
            indent=2,
        )
    )

    print("Verified results:", destination)
    print("No additional GPU training performed.")

    return collection


def main():
    """Run frozen DPO result collection."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--original",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--submission",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--parent",
        required=True,
        choices=sorted(PARENTS),
    )

    parser.add_argument(
        "--trial",
        required=True,
        choices=sorted(TRIALS),
    )

    parser.add_argument(
        "--original-run",
        required=True,
    )

    parser.add_argument(
        "--original-attempt",
        default="1",
    )

    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS,
    )

    args = parser.parse_args()

    collect(
        source=args.source,
        original=args.original,
        submission=args.submission,
        parent=args.parent,
        trial=args.trial,
        run=args.original_run,
        attempt=args.original_attempt,
        results=args.results,
    )


if __name__ == "__main__":
    main()
