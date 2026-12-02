import argparse
import hashlib
import json
from pathlib import Path

from alignlab.evaluation.dpo_comparison import (
    compare_experiments,
    render_markdown,
)
from alignlab.evaluation.dpo_sweep import DPOSweep

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "configs/dpo-sweep.json"
RESULTS = ROOT / "results/dpo-experiments"


def load_json(path):
    """Load a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, payload):
    """Save a JSON artifact."""
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path):
    """Calculate a file fingerprint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inventory(directory):
    """Verify diagnostics artifact integrity."""
    inventory = load_json(directory / "artifact_inventory.json")

    required = {
        "diagnostics.json",
        "diagnostics.md",
    }

    if not required.issubset(inventory):
        raise ValueError("Incomplete diagnostics inventory")

    for name, expected in inventory.items():
        path = directory / name

        if Path(name).name != name:
            raise ValueError("Unsafe inventory filename")

        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing diagnostics artifact: {name}")

        if sha256_file(path) != expected:
            raise ValueError(f"Artifact fingerprint mismatch: {name}")


def load_reports(source, parent, sweep):
    """Load verified diagnostics for a selected parent."""
    reports = []

    for path in sorted(source.rglob("diagnostics.json")):
        report = load_json(path)

        if report.get("experiment_type") != "dpo_diagnostics":
            continue

        if report.get("parent_id") != parent:
            continue

        if report["run_id"].startswith("synthetic-"):
            raise ValueError("Synthetic experiment cannot be published")

        verify_inventory(path.parent)

        expected = sweep.get_trial(report["trial_id"])

        if report["configuration"] != expected:
            raise ValueError(f"Trial configuration mismatch: {report['trial_id']}")

        reports.append(report)

    return reports


def generate_comparison(source, parent, output, require_complete):
    """Generate a comparison from collected experiments."""
    sweep = DPOSweep.load(SWEEP)

    reports = load_reports(
        source,
        parent,
        sweep,
    )

    expected_trials = [trial["trial_id"] for trial in sweep.list_trials()]

    comparison = compare_experiments(
        reports,
        expected_trials=expected_trials,
    )

    if require_complete and not comparison["sweep_complete"]:
        raise RuntimeError(f"Incomplete sweep: {comparison['missing_trials']}")

    output.mkdir(parents=True, exist_ok=True)

    save_json(
        output / "comparison.json",
        comparison,
    )

    markdown = render_markdown(comparison)

    (output / "comparison.md").write_text(
        markdown,
        encoding="utf-8",
    )

    inventory = {
        name: sha256_file(output / name)
        for name in (
            "comparison.json",
            "comparison.md",
        )
    }

    save_json(
        output / "artifact_inventory.json",
        inventory,
    )

    print(markdown)
    print("Comparison saved:", output)
    print("No GPU resources consumed.")

    return comparison


def main():
    """Run offline hyperparameter comparison."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--parent",
        required=True,
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=RESULTS,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--require-complete",
        action="store_true",
    )

    args = parser.parse_args()

    generate_comparison(
        args.source,
        args.parent,
        args.output,
        args.require_complete,
    )


if __name__ == "__main__":
    main()
