import argparse
import hashlib
import json
from pathlib import Path

from alignlab.evaluation.statistical import (
    analyze_statistics,
    render_markdown,
)

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "results/three-way" / "evaluation-46555343208-attempt-1" / "three_way_comparison.json"
)

OUTPUT = ROOT / "results/statistical-evaluation" / "ultrafeedback-clean-v1"


def sha256_file(path):
    """Fingerprint a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, payload):
    """Write a JSON artifact."""
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def generate(source, output, iterations, seed):
    """Analyze an existing evaluation report."""
    report = json.loads(source.read_text(encoding="utf-8"))

    if report.get("examples") != 500:
        raise ValueError("Expected the 500-example clean benchmark")

    result = analyze_statistics(
        report,
        iterations=iterations,
        seed=seed,
        require_clean=True,
    )

    result["source"] = {
        "filename": source.name,
        "sha256": sha256_file(source),
        "evaluation_schema_version": report.get("evaluation_schema_version"),
        "run_id": report.get("run_id"),
    }

    output.mkdir(parents=True, exist_ok=True)

    save_json(
        output / "statistics.json",
        result,
    )

    markdown = render_markdown(result)

    (output / "statistics.md").write_text(
        markdown,
        encoding="utf-8",
    )

    inventory = {
        name: sha256_file(output / name)
        for name in (
            "statistics.json",
            "statistics.md",
        )
    }

    save_json(
        output / "artifact_inventory.json",
        inventory,
    )

    print(markdown)
    print("Statistical evaluation completed.")
    print("No GPU resources consumed.")

    return result


def main():
    """Run offline statistical evaluation."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=Path,
        default=SOURCE,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    generate(
        args.source,
        args.output,
        args.iterations,
        args.seed,
    )


if __name__ == "__main__":
    main()
