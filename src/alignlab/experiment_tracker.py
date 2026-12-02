import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from alignlab.dashboard import verify_inventory

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

EXPERIMENT_TYPES = {
    "profiled_sft_training": "SFT Training",
    "sft_diagnostics": "SFT Diagnostics",
    "dpo_hyperparameter_trial": "DPO Training",
    "frozen_dpo_hyperparameter_trial": "DPO Staging",
    "dpo_diagnostics": "DPO Diagnostics",
    "frozen_dpo_submission": "DPO Submission",
    "frozen_dpo_submission_validation": "Submission Validation",
    "dpo_hyperparameter_comparison": "DPO Comparison",
    "context_length_sensitivity": "Context Sensitivity",
    "paired_statistical_evaluation": "Statistical Evaluation",
    "preference_error_analysis": "Error Analysis",
    "frozen_dpo_selection": "Dataset Integrity",
    "verified_sft_distribution": "Adapter Distribution",
    "registered_sft_distribution": "Adapter Distribution",
    "three_way_evaluation": "Model Evaluation",
}

COMPLETED_TYPES = {
    "sft_diagnostics",
    "dpo_diagnostics",
    "dpo_hyperparameter_comparison",
    "context_length_sensitivity",
    "paired_statistical_evaluation",
    "preference_error_analysis",
    "three_way_evaluation",
}


def read_report(path):
    """Read a structured experiment report."""
    with Path(path).open(encoding="utf-8") as stream:
        payload = json.load(stream)

    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")

    return payload


def fingerprint(path):
    """Calculate a file SHA-256 digest."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def classify_report(payload, filename):
    """Identify supported experiment report types."""
    experiment_type = payload.get("experiment_type")

    if experiment_type in EXPERIMENT_TYPES:
        return experiment_type

    if filename == "three_way_comparison.json":
        if all(model in payload for model in ("base", "sft", "dpo")):
            return "three_way_evaluation"

    return None


def is_synthetic(payload):
    """Identify explicitly marked synthetic reports."""
    if payload.get("synthetic") is True:
        return True

    if payload.get("simulated") is True:
        return True

    for key in ("run_id", "experiment_id"):
        value = str(payload.get(key, "")).lower()

        if value.startswith(("synthetic-", "simulated-", "fixture-")):
            return True

    return False


def experiment_status(payload, experiment_type):
    """Distinguish planning, staging, and completed results."""
    if payload.get("passed") is False:
        return "failed"

    if experiment_type == "frozen_dpo_submission":
        if payload.get("runtime_verified") is True:
            return "runtime_verified"

        if payload.get("training_completed") is True:
            return "completed"

        if payload.get("gpu_submitted") is True:
            return "submitted"

        return "pending"

    if experiment_type == "frozen_dpo_submission_validation":
        if payload.get("passed") is True:
            return "validated"

        return "pending"

    if experiment_type == "frozen_dpo_hyperparameter_trial":
        return "staged"

    if experiment_type == "profiled_sft_training":
        return "configured"

    if experiment_type == "dpo_hyperparameter_trial":
        if (
            payload.get("passed") is True
            and payload.get("global_step") == payload.get("expected_steps")
            and isinstance(payload.get("global_step"), int)
            and payload["global_step"] > 0
        ):
            return "completed"

        return "configured"

    if experiment_type == "frozen_dpo_selection":
        return "verified" if payload.get("passed") is True else "pending"

    if experiment_type in {
        "verified_sft_distribution",
        "registered_sft_distribution",
    }:
        if (
            payload.get("passed") is True
            and payload.get("published") is True
            and payload.get("dry_run") is False
        ):
            return "verified"

        return "pending"

    if experiment_type == "dpo_hyperparameter_comparison":
        if payload.get("sweep_complete") is False:
            return "partial"

    if experiment_type in COMPLETED_TYPES:
        return "reported"

    return "recorded"


def nested_value(payload, *keys):
    """Safely retrieve nested metadata."""
    current = payload

    for key in keys:
        if not isinstance(current, dict):
            return None

        current = current.get(key)

    return current


def first_available(*values):
    """Return the first nonempty value."""
    for value in values:
        if value is not None and value != "":
            return value

    return None


def extract_metrics(payload, experiment_type):
    """Extract available numerical experiment metrics."""
    metrics = {}

    candidates = {
        "Training examples": first_available(
            nested_value(payload, "configuration", "training_examples"),
            payload.get("training_examples"),
            nested_value(payload, "training", "selected_count"),
        ),
        "Validation examples": first_available(
            nested_value(payload, "configuration", "validation_examples"),
            payload.get("validation_examples"),
            nested_value(payload, "validation", "selected_count"),
        ),
        "Learning rate": nested_value(payload, "configuration", "learning_rate"),
        "Beta": nested_value(payload, "configuration", "beta"),
        "Optimizer steps": first_available(
            payload.get("global_step"),
            nested_value(payload, "efficiency", "optimizer_steps"),
        ),
        "Evaluation examples": first_available(
            payload.get("examples"),
            nested_value(payload, "identity", "examples"),
        ),
        "Validation loss": first_available(
            nested_value(payload, "validation", "final_loss"),
            nested_value(
                payload,
                "final_validation_metrics",
                "eval_loss",
            ),
        ),
        "Reward accuracy": nested_value(payload, "validation", "reward_accuracy"),
        "Runtime seconds": nested_value(payload, "efficiency", "runtime_seconds"),
    }

    if experiment_type == "three_way_evaluation":
        for model in ("base", "sft", "dpo"):
            candidates[f"{model.upper()} accuracy"] = nested_value(
                payload, model, "preference_accuracy"
            )

    if experiment_type == "paired_statistical_evaluation":
        for model in ("base", "sft", "dpo"):
            candidates[f"{model.upper()} accuracy"] = nested_value(
                payload, "models", model, "accuracy"
            )

    for name, value in candidates.items():
        if type(value) in (int, float):
            if math.isfinite(value):
                metrics[name] = value

    return metrics


def index_report(path, root):
    """Convert a report into a searchable experiment record."""
    path = Path(path)
    root = Path(root)

    if path.is_symlink():
        raise ValueError("Symbolic link reports are unsupported")

    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Report outside results directory")

    payload = read_report(path)

    experiment_type = classify_report(payload, path.name)

    if experiment_type is None or is_synthetic(payload):
        return None

    relative_path = path.relative_to(root).as_posix()

    parent = first_available(
        payload.get("parent_id"),
        nested_value(payload, "parent", "model_id"),
        nested_value(payload, "compatibility_identity", "parent_id"),
    )

    run_id = first_available(
        payload.get("run_id"),
        payload.get("experiment_id"),
        path.parent.name,
    )

    selection = first_available(
        payload.get("selection_fingerprint"),
        nested_value(
            payload,
            "dataset_selection",
            "selection_fingerprint",
        ),
        nested_value(
            payload,
            "identity",
            "selection_fingerprint",
        ),
        nested_value(
            payload,
            "evaluation_selection",
            "selection_fingerprint",
        ),
    )

    try:
        inventory = verify_inventory(path.parent)
        integrity = inventory["status"]

        if integrity == "verified":
            listed = {item["file"] for item in inventory["files"]}

            if path.name not in listed:
                integrity = "not_listed"

    except (OSError, ValueError, KeyError, TypeError):
        integrity = "failed"

    return {
        "artifact_id": hashlib.sha256(relative_path.encode("utf-8")).hexdigest(),
        "run_id": str(run_id),
        "experiment_type": experiment_type,
        "category": EXPERIMENT_TYPES[experiment_type],
        "status": experiment_status(payload, experiment_type),
        "parent": parent,
        "profile": payload.get("profile"),
        "trial": payload.get("trial_id"),
        "selection_fingerprint": selection,
        "experiment_fingerprint": payload.get("experiment_fingerprint"),
        "integrity": integrity,
        "path": relative_path,
        "sha256": fingerprint(path),
        "size_bytes": path.stat().st_size,
        "metrics": extract_metrics(payload, experiment_type),
    }


def discover_experiments(root=RESULTS):
    """Discover experiment artifacts without remote access."""
    root = Path(root)

    records = []
    errors = []

    if not root.is_dir():
        return {
            "records": records,
            "errors": errors,
        }

    for path in sorted(root.rglob("*.json")):
        try:
            record = index_report(path, root)

            if record is not None:
                records.append(record)

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            errors.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "error": str(exc),
                }
            )

    return {
        "records": records,
        "errors": errors,
    }


def filter_experiments(
    records,
    query="",
    categories=None,
    statuses=None,
    parents=None,
    integrity=None,
):
    """Filter indexed experiment records."""
    query = query.strip().lower()
    result = []

    for record in records:
        if categories is not None:
            if record["category"] not in categories:
                continue

        if statuses is not None:
            if record["status"] not in statuses:
                continue

        if parents is not None:
            if record["parent"] not in parents:
                continue

        if integrity is not None:
            if record["integrity"] not in integrity:
                continue

        searchable = " ".join(
            str(record.get(key) or "")
            for key in (
                "run_id",
                "category",
                "status",
                "parent",
                "profile",
                "trial",
                "path",
                "selection_fingerprint",
                "experiment_fingerprint",
            )
        ).lower()

        if query and query not in searchable:
            continue

        result.append(record)

    return result


def summarize_experiments(records):
    """Summarize artifacts and distinct recorded run IDs."""
    return {
        "artifacts": len(records),
        "distinct_run_ids": len({record["run_id"] for record in records}),
        "categories": dict(sorted(Counter(record["category"] for record in records).items())),
        "statuses": dict(sorted(Counter(record["status"] for record in records).items())),
        "integrity": dict(sorted(Counter(record["integrity"] for record in records).items())),
    }


def comparison_rows(records):
    """Compare metadata and available metrics descriptively."""
    if not records:
        return []

    fields = (
        "category",
        "status",
        "parent",
        "profile",
        "trial",
        "selection_fingerprint",
        "experiment_fingerprint",
        "integrity",
    )

    rows = []

    for field in fields:
        rows.append(
            {
                "Field": field,
                **{record["artifact_id"]: record.get(field) for record in records},
            }
        )

    metrics = sorted({name for record in records for name in record["metrics"]})

    for metric in metrics:
        rows.append(
            {
                "Field": metric,
                **{record["artifact_id"]: record["metrics"].get(metric) for record in records},
            }
        )

    return rows


def load_indexed_report(record, root=RESULTS):
    """Reload an indexed artifact and verify its fingerprint."""
    root = Path(root)
    path = root / record["path"]

    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Unsafe report path")

    if path.is_symlink():
        raise ValueError("Unsafe symbolic link")

    if fingerprint(path) != record["sha256"]:
        raise ValueError("Report changed since indexing")

    return read_report(path)
