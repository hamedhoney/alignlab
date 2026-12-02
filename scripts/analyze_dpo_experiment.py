import argparse
import hashlib
import json
from pathlib import Path

from alignlab.evaluation.dpo_diagnostics import (
    analyze_dpo,
    render_markdown,
)


def load_json(path):
    """Read a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, payload):
    """Write a structured JSON artifact."""
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def sha256_file(path):
    """Calculate a SHA-256 file fingerprint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(experiment_path, report_path, output):
    """Validate and analyze a completed experiment."""
    experiment = load_json(experiment_path)
    report = load_json(report_path)

    diagnostics = analyze_dpo(experiment, report)

    diagnostics["source_artifacts"] = {
        "experiment_sha256": sha256_file(experiment_path),
        "training_report_sha256": sha256_file(report_path),
    }

    output.mkdir(parents=True, exist_ok=True)

    save_json(
        output / "diagnostics.json",
        diagnostics,
    )

    markdown = render_markdown(diagnostics)

    (output / "diagnostics.md").write_text(
        markdown,
        encoding="utf-8",
    )

    inventory = {
        name: sha256_file(output / name)
        for name in (
            "diagnostics.json",
            "diagnostics.md",
        )
    }

    save_json(
        output / "artifact_inventory.json",
        inventory,
    )

    print(markdown)
    print("Diagnostics saved:", output)
    print("No GPU resources consumed.")

    return diagnostics


def main():
    """Run offline DPO experiment analysis."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    analyze(
        args.experiment,
        args.report,
        args.output,
    )


if __name__ == "__main__":
    main()
