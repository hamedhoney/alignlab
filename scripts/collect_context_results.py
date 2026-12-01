import argparse
import json
import math
import zipfile
from pathlib import Path

from alignlab.evaluation.context_analysis import (
    context_length,
    experiment_identity,
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "results/context-sensitivity"

MODELS = ("base", "sft", "dpo")
REPORT_NAME = "three_way_comparison.json"


def load_candidates(directory: Path) -> list[dict]:
    """Load evaluation reports from files and ZIP archives."""
    reports = []

    for path in directory.rglob(REPORT_NAME):
        reports.append(
            json.loads(path.read_text(encoding="utf-8"))
        )

    for path in directory.rglob("*.zip"):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if Path(name).name != REPORT_NAME:
                    continue

                reports.append(
                    json.loads(archive.read(name))
                )

    return reports


def find_current_report(
    directory: Path,
    run_id: str,
) -> dict:
    """Reject stale or conflicting Kaggle outputs."""
    reports = [
        report
        for report in load_candidates(directory)
        if report.get("run_id") == run_id
    ]

    if not reports:
        raise RuntimeError(
            f"No evaluation report found for run {run_id}"
        )

    reference = reports[0]

    if any(report != reference for report in reports[1:]):
        raise RuntimeError(
            "Conflicting reports found for the same run"
        )

    return reference


def validate_report(
    report: dict,
    baseline: dict,
    expected_length: int,
) -> None:
    """Validate experimental conditions and evaluation completeness."""
    if report.get("evaluation_schema_version") != 3:
        raise ValueError("Expected evaluation schema v3")

    if report.get("benchmark_id") != "ultrafeedback-clean-v1":
        raise ValueError("Unexpected benchmark")

    if report.get("examples") != 500:
        raise ValueError("Expected exactly 500 evaluation pairs")

    if context_length(report) != expected_length:
        raise ValueError("Context length mismatch")

    current_identity = experiment_identity(report)
    baseline_identity = experiment_identity(baseline)

    if current_identity != baseline_identity:
        differences = [
            key
            for key in baseline_identity
            if current_identity[key] != baseline_identity[key]
        ]

        raise ValueError(
            f"Experimental conditions changed: {differences}"
        )

    for key in (
        "torch_version",
        "transformers_version",
        "peft_version",
    ):
        if report.get(key) != baseline.get(key):
            raise ValueError(
                f"Software environment changed: {key}"
            )

    for name in ("sft", "dpo"):
        current = report["adapter_integrity"][name]
        original = baseline["adapter_integrity"][name]

        if current["sha256"] != original["sha256"]:
            raise ValueError(
                f"Loaded {name} tensor fingerprint changed"
            )

        if current["parameter_count"] != original["parameter_count"]:
            raise ValueError(
                f"Loaded {name} parameter count changed"
            )

    for name in MODELS:
        model = report[name]
        rows = model["per_example"]

        if len(rows) != 500:
            raise ValueError(
                f"Incomplete evaluation for {name}"
            )

        indices = [
            row["index"] for row in rows
        ]

        if indices != list(range(500)):
            raise ValueError(
                f"Invalid evaluation indices for {name}"
            )

        for row in rows:
            for key in (
                "margin",
                "total_margin",
                "chosen_logprob",
                "rejected_logprob",
            ):
                if not math.isfinite(float(row[key])):
                    raise ValueError(
                        f"Nonfinite {key} for {name}"
                    )

            if type(row["correct"]) is not bool:
                raise ValueError(
                    f"Invalid correctness value for {name}"
                )

            if row["correct"] != (row["margin"] > 0):
                raise ValueError(
                    f"Inconsistent correctness for {name}"
                )

        accuracy = sum(
            row["correct"] for row in rows
        ) / len(rows)

        if not math.isclose(
            accuracy,
            model["preference_accuracy"],
            abs_tol=1e-8,
        ):
            raise ValueError(
                f"Accuracy mismatch for {name}"
            )

        truncated = sum(
            row["truncated"] for row in rows
        )

        if not math.isclose(
            truncated / len(rows),
            model["truncation"]["pair_rate"],
            abs_tol=1e-8,
        ):
            raise ValueError(
                f"Truncation mismatch for {name}"
            )


def main() -> None:
    """Collect a verified context-length experiment."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--experiment",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    experiment = json.loads(
        args.experiment.read_text(encoding="utf-8")
    )

    baseline = json.loads(
        args.baseline.read_text(encoding="utf-8")
    )

    if context_length(baseline) != 512:
        raise RuntimeError("Expected a 512-token baseline")

    run_id = experiment["run_id"]
    max_length = experiment["max_length"]

    report = find_current_report(
        args.source,
        run_id,
    )

    validate_report(
        report,
        baseline,
        max_length,
    )

    destination = (
        OUTPUT
        / f"context-{max_length}"
        / run_id
    )

    destination.mkdir(
        parents=True,
        exist_ok=False,
    )

    report_path = destination / REPORT_NAME

    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    (destination / "experiment.json").write_text(
        json.dumps(experiment, indent=2) + "\n",
        encoding="utf-8",
    )

    pointer = {
        "run_id": run_id,
        "max_length": max_length,
        "report_path": report_path.relative_to(ROOT).as_posix(),
    }

    latest = destination.parent / "latest.json"

    latest.write_text(
        json.dumps(pointer, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Verified experiment:", run_id)
    print("Saved:", report_path)

    for name in MODELS:
        model = report[name]
        accuracy = model["preference_accuracy"]
        truncation = model["truncation"]["pair_rate"]

        print(
            f"{name}: accuracy={accuracy:.2%}, "
            f"truncation={truncation:.2%}"
        )


if __name__ == "__main__":
    main()
