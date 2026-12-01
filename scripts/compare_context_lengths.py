import argparse
import json
from pathlib import Path

from alignlab.evaluation.context_analysis import (
    build_context_comparison,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/context-sensitivity"


def render_markdown(report: dict) -> str:
    """Render a context-length comparison."""
    lines = [
        "# Context-Length Sensitivity Analysis",
        "",
        f"Benchmark: `{report['identity']['benchmark_id']}`",
        "",
        f"Evaluation examples: {report['identity']['examples']}",
        "",
        f"Baseline length: {report['baseline_length']} tokens",
        "",
        "## Preference accuracy and efficiency",
        "",
        "| Model | Tokens | Accuracy | Delta (pp) | Truncation | Pairs/s | Runtime ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for row in report["results"]:
        lines.append(
            f"| {row['model']} "
            f"| {row['max_length']} "
            f"| {row['accuracy']:.2%} "
            f"| {row['accuracy_change_pp']:+.2f} "
            f"| {row['truncation_rate']:.2%} "
            f"| {row['pairs_per_second']:.2f} "
            f"| {row['runtime_ratio']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "## Truncation diagnostics",
            "",
            "| Model | Tokens | Prompt | Chosen | Rejected |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for row in report["results"]:
        lines.append(
            f"| {row['model']} "
            f"| {row['max_length']} "
            f"| {row['prompt_truncation_rate']:.2%} "
            f"| {row['chosen_truncation_rate']:.2%} "
            f"| {row['rejected_truncation_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "All reports must share the same recorded benchmark, "
            "model fingerprints, and scoring protocol.",
            "",
            "Accuracy changes reflect sensitivity to context length, not changes in training.",
            "",
            "Runtime comparisons may be affected by GPU allocation and execution environment.",
            "",
            "Untruncated subsets can differ across context lengths.",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    """Generate context sensitivity artifacts."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reports",
        nargs="+",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
    )

    args = parser.parse_args()

    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]

    comparison = build_context_comparison(reports)

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = args.output / "comparison.json"
    markdown_path = args.output / "comparison.md"

    json_path.write_text(
        json.dumps(
            comparison,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    markdown_path.write_text(
        render_markdown(comparison),
        encoding="utf-8",
    )

    print(f"Generated: {json_path}")
    print(f"Generated: {markdown_path}")


if __name__ == "__main__":
    main()
