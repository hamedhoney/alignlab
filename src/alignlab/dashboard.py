import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

MODELS = ("base", "sft", "dpo")

BENCHMARK_ID = "ultrafeedback-clean-v1"

EVALUATION_PATH = (
    RESULTS / "three-way" / "evaluation-46555343208-attempt-1" / "three_way_comparison.json"
)


def load_json(path):
    """Load a JSON object from disk."""
    path = Path(path)

    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)

    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path.name}")

    return payload


def sha256_file(path):
    """Calculate an artifact fingerprint."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_inventory(directory):
    """Check artifact consistency against its recorded inventory."""
    directory = Path(directory)
    inventory_path = directory / "artifact_inventory.json"

    if not inventory_path.is_file():
        return {
            "status": "unavailable",
            "passed": False,
            "files": [],
        }

    inventory = load_json(inventory_path)

    files = []

    for name, expected in sorted(inventory.items()):
        path = directory / name

        safe = Path(name).name == name and not path.is_symlink() and path.is_file()

        actual = sha256_file(path) if safe else None

        files.append(
            {
                "file": name,
                "expected_sha256": expected,
                "actual_sha256": actual,
                "passed": safe and actual == expected,
            }
        )

    passed = bool(files) and all(item["passed"] for item in files)

    return {
        "status": "verified" if passed else "failed",
        "passed": passed,
        "files": files,
    }


def discover_reports(
    filename,
    experiment_type=None,
    root=RESULTS,
):
    """Discover compatible nonsynthetic experiment reports."""
    reports = []

    for path in sorted(Path(root).rglob(filename)):
        if path.is_symlink():
            continue

        try:
            payload = load_json(path)
        except (OSError, ValueError):
            continue

        if experiment_type is not None:
            if payload.get("experiment_type") != experiment_type:
                continue

        run_id = str(payload.get("run_id", ""))

        if run_id.startswith("synthetic-"):
            continue

        reports.append(
            {
                "path": path,
                "data": payload,
            }
        )

    return reports


def load_registry(root=ROOT):
    """Load the repository model registry."""
    payload = load_json(Path(root) / "configs/model-registry.json")

    models = payload.get("models")

    if not isinstance(models, dict):
        raise ValueError("Invalid model registry")

    return models


def registry_rows(models):
    """Convert registry entries into display rows."""
    rows = []

    for model_id, model in sorted(models.items()):
        rows.append(
            {
                "Model": model_id,
                "Method": model.get("method"),
                "Status": model.get("status"),
                "Parent": model.get("parent"),
                "Profile": model.get("profile"),
                "Training examples": model.get("training_examples"),
                "Distribution verified": model.get(
                    "distribution_verified",
                    False,
                ),
            }
        )

    return rows


def resolve_lineage(models, model_id):
    """Resolve model ancestry while rejecting cycles."""
    lineage = []
    visited = set()

    current = model_id

    while current is not None:
        if current in visited:
            raise ValueError("Model lineage contains a cycle")

        if current not in models:
            raise ValueError(f"Unknown model: {current}")

        visited.add(current)
        lineage.append(current)

        current = models[current].get("parent")

    return list(reversed(lineage))


def evaluation_rows(report):
    """Extract comparable model evaluation metrics."""
    rows = []

    for model in MODELS:
        result = report[model]

        rows.append(
            {
                "Model": model.upper(),
                "Preference accuracy": result["preference_accuracy"],
                "Total logprob accuracy": result.get("total_logprob_accuracy"),
                "Mean margin": result.get("mean_margin"),
                "Runtime (seconds)": result.get("evaluation_seconds"),
            }
        )

    return rows


def statistical_rows(report):
    """Flatten statistical comparisons for visualization."""
    rows = []

    for name, result in report["comparisons"].items():
        interval = result["paired_confidence_interval"]

        rows.append(
            {
                "Comparison": name,
                "Difference (pp)": result["accuracy_difference_pp"],
                "Lower CI (pp)": 100 * interval["lower"],
                "Upper CI (pp)": 100 * interval["upper"],
                "Raw p-value": result["raw_p_value"],
                "Adjusted p-value": result["adjusted_p_value"],
                "Significant": result["significant"],
            }
        )

    return rows


def error_rows(report):
    """Extract scoring and response-length diagnostics."""
    rows = []

    for model, result in report["models"].items():
        scoring = result["scoring_comparison"]

        primary = result["mean_token_length_preference"]

        secondary = result["total_logprob_length_preference"]

        rows.append(
            {
                "Model": model.upper(),
                "Mean-token accuracy": scoring["mean_token_accuracy"],
                "Total accuracy": scoring["total_logprob_accuracy"],
                "Scoring disagreement": scoring["disagreement_rate"],
                "Mean-token shorter rate": primary["shorter_selection_rate"],
                "Total shorter rate": secondary["shorter_selection_rate"],
            }
        )

    return rows


def context_rows(report):
    """Flatten context sensitivity observations."""
    if report.get("experiment_type") != ("context_length_sensitivity"):
        raise ValueError("Invalid context sensitivity report")

    rows = []

    for result in report["results"]:
        rows.append(
            {
                "Model": result["model"].upper(),
                "Context length": result["max_length"],
                "Accuracy": result["accuracy"],
                "Total accuracy": result["total_logprob_accuracy"],
                "Truncation rate": result["truncation_rate"],
                "Runtime (seconds)": result["evaluation_seconds"],
                "Pairs per second": result["pairs_per_second"],
            }
        )

    return rows


def summarize_selection(selection):
    """Summarize frozen dataset integrity."""
    audits = selection["audits"]

    return {
        "parent": selection["parent"]["model_id"],
        "training_examples": selection["training"]["selected_count"],
        "validation_examples": selection["validation"]["selected_count"],
        "selection_fingerprint": selection["selection_fingerprint"],
        "audit_count": len(audits),
        "passed_audits": sum(
            audit["passed"] is True and audit["overlap_count"] == 0 for audit in audits
        ),
        "passed": (
            selection.get("passed") is True
            and bool(audits)
            and all(audit["passed"] is True and audit["overlap_count"] == 0 for audit in audits)
        ),
    }
