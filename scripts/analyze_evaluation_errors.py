import argparse
import csv
import hashlib
import json
from pathlib import Path

from alignlab.evaluation.error_analysis import (
    analyze_errors,
    render_markdown,
)

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "results/three-way" / "evaluation-46555343208-attempt-1" / "three_way_comparison.json"
)

OUTPUT = ROOT / "results/error-analysis" / "ultrafeedback-clean-v1"


def sha256_file(path):
    """Calculate an artifact fingerprint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, payload):
    """Write a JSON artifact."""
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_examples(path, report):
    """Export paired per-example observations for visualization."""
    fields = [
        "index",
        "prompt_tokens",
        "chosen_tokens",
        "rejected_tokens",
        "original_chosen_tokens",
        "original_rejected_tokens",
        "length_difference",
        "truncated",
        "base_correct",
        "sft_correct",
        "dpo_correct",
        "base_margin",
        "sft_margin",
        "dpo_margin",
        "base_total_correct",
        "sft_total_correct",
        "dpo_total_correct",
        "correctness_pattern",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
        )

        writer.writeheader()

        for index in range(report["examples"]):
            base = report["base"]["per_example"][index]
            sft = report["sft"]["per_example"][index]
            dpo = report["dpo"]["per_example"][index]

            row = {
                "index": index,
                "prompt_tokens": base["prompt_tokens"],
                "chosen_tokens": base["chosen_tokens"],
                "rejected_tokens": base["rejected_tokens"],
                "original_chosen_tokens": base["original_chosen_tokens"],
                "original_rejected_tokens": base["original_rejected_tokens"],
                "length_difference": (base["chosen_tokens"] - base["rejected_tokens"]),
                "truncated": base["truncated"],
                "correctness_pattern": "".join(
                    str(int(item["correct"])) for item in (base, sft, dpo)
                ),
            }

            for name, item in (
                ("base", base),
                ("sft", sft),
                ("dpo", dpo),
            ):
                row[f"{name}_correct"] = item["correct"]
                row[f"{name}_margin"] = item["margin"]
                row[f"{name}_total_correct"] = item["total_correct"]

            writer.writerow(row)


def generate(source, output):
    """Analyze an existing evaluation without model inference."""
    report = json.loads(source.read_text(encoding="utf-8"))

    if report.get("examples") != 500:
        raise ValueError("Expected 500 evaluation examples")

    result = analyze_errors(
        report,
        require_clean=True,
    )

    result["source"] = {
        "filename": source.name,
        "sha256": sha256_file(source),
        "run_id": report.get("run_id"),
        "evaluation_schema_version": report.get("evaluation_schema_version"),
    }

    output.mkdir(parents=True, exist_ok=True)

    save_json(
        output / "error_analysis.json",
        result,
    )

    markdown = render_markdown(result)

    (output / "error_analysis.md").write_text(
        markdown,
        encoding="utf-8",
    )

    write_examples(
        output / "per_example.csv",
        report,
    )

    save_json(
        output / "hardest_examples.json",
        result["shared_errors"]["hardest_examples"],
    )

    names = (
        "error_analysis.json",
        "error_analysis.md",
        "per_example.csv",
        "hardest_examples.json",
    )

    inventory = {name: sha256_file(output / name) for name in names}

    save_json(
        output / "artifact_inventory.json",
        inventory,
    )

    print(markdown)
    print("Error analysis completed.")
    print("No GPU resources consumed.")

    return result


def main():
    """Run offline evaluation error analysis."""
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

    args = parser.parse_args()

    generate(
        args.source,
        args.output,
    )


if __name__ == "__main__":
    main()
