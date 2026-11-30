import argparse
import json
from pathlib import Path

from alignlab.data.integrity import (
    compare_manifests,
    verify_manifest,
)


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))

    if not verify_manifest(manifest):
        raise ValueError(f"Invalid manifest fingerprint: {path}")

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect exact dataset contamination.")

    parser.add_argument(
        "--train",
        type=Path,
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--evaluation",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/dataset_audit.json"),
    )

    parser.add_argument(
        "--max-contamination",
        type=float,
        default=0.0,
    )

    args = parser.parse_args()

    if not 0 <= args.max_contamination <= 1:
        parser.error("--max-contamination must be between 0 and 1")

    evaluation = load_manifest(args.evaluation)

    comparisons = [compare_manifests(load_manifest(path), evaluation) for path in args.train]

    passed = all(
        comparison["prompt_contamination_rate"] is not None
        and comparison["prompt_contamination_rate"] <= args.max_contamination
        and comparison["overlapping_unique_records"] == 0
        for comparison in comparisons
    )

    report = {
        "schema_version": 1,
        "max_contamination": args.max_contamination,
        "comparisons": comparisons,
        "passed": passed,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))

    if not passed:
        print("Dataset integrity audit failed.")
        return 1

    print("Dataset integrity audit passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
