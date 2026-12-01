import argparse
import hashlib
import json
from pathlib import Path

from alignlab.evaluation.paired_analysis import (
    build_paired_analysis,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/context-sensitivity"

BASELINE = (
    ROOT / "results/three-way" / "evaluation-46555343208-attempt-1" / "three_way_comparison.json"
)

CONTEXT_LENGTHS = (1024, 2048, 4096)


def percentage(value: float | None) -> str:
    """Format an optional accuracy."""
    return "N/A" if value is None else f"{value:.2%}"


def number(value: float | None) -> str:
    """Format an optional statistic."""
    return "N/A" if value is None else f"{value:.4f}"


def resolve_reports() -> list[Path]:
    """Resolve baseline and published context experiments."""
    paths = [BASELINE]

    for length in CONTEXT_LENGTHS:
        pointer = OUTPUT / f"context-{length}/latest.json"

        if not pointer.is_file():
            continue

        metadata = json.loads(pointer.read_text(encoding="utf-8"))

        path = (ROOT / metadata["report_path"]).resolve()

        if not path.is_relative_to(OUTPUT.resolve()):
            raise ValueError("Invalid context report path")

        paths.append(path)

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    if len(paths) < 2:
        raise RuntimeError("Insufficient evaluation reports")

    return paths


def render_comparison(row: dict) -> str:
    """Render common paired comparison statistics."""
    delta = 100 * row["accuracy_difference"]
    lower = 100 * row["difference_ci_lower"]
    upper = 100 * row["difference_ci_upper"]

    transitions = row["transitions"]

    return (
        f"| {delta:+.2f} "
        f"| {lower:+.2f} to {upper:+.2f} "
        f"| {transitions['improved']} "
        f"| {transitions['worsened']} "
        f"| {row['adjusted_p_value']:.4f} |"
    )


def render_markdown(report: dict) -> str:
    """Render statistical analysis as GitHub Markdown."""
    lines = [
        "# Paired Context-Length Sensitivity Analysis",
        "",
        f"Benchmark: `{report['identity']['benchmark_id']}`",
        "",
        f"Evaluation pairs: {report['identity']['examples']}",
        "",
        f"Bootstrap iterations: {report['bootstrap_iterations']}",
        "",
        "## Context-length comparisons",
        "",
        "| Model | Reference | Candidate | Delta (pp) | "
        "95% CI (pp) | Improved | Worsened | Adjusted p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in report["context_comparisons"]:
        lines.append(
            f"| {row['model']} "
            f"| {row['reference_length']} "
            f"| {row['candidate_length']} " + render_comparison(row)
        )

    lines.extend(
        [
            "",
            "## Prediction stability",
            "",
            "| Model | Reference | Candidate | Flip rate | Agreement | Pearson r | Spearman rho |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for row in report["context_comparisons"]:
        transitions = row["transitions"]

        lines.append(
            f"| {row['model']} "
            f"| {row['reference_length']} "
            f"| {row['candidate_length']} "
            f"| {transitions['flip_rate']:.2%} "
            f"| {transitions['agreement_rate']:.2%} "
            f"| {number(row['pearson_margin_correlation'])} "
            f"| {number(row['spearman_margin_correlation'])} |"
        )

    lines.extend(
        [
            "",
            "## Truncation subgroup analysis",
            "",
            "| Model | Reference | Candidate | Subgroup | "
            "N | Reference accuracy | Candidate accuracy |",
            "|---|---:|---:|---|---:|---:|---:|",
        ]
    )

    for row in report["context_comparisons"]:
        for name, group in row["truncation_subgroups"].items():
            lines.append(
                f"| {row['model']} "
                f"| {row['reference_length']} "
                f"| {row['candidate_length']} "
                f"| {name} "
                f"| {group['examples']} "
                f"| {percentage(group['reference_accuracy'])} "
                f"| {percentage(group['candidate_accuracy'])} |"
            )

    final_length = report["final_context_length"]

    lines.extend(
        [
            "",
            f"## Model comparisons at {final_length} tokens",
            "",
            "| Reference | Candidate | Delta (pp) | "
            "95% CI (pp) | Improved | Worsened | Adjusted p |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )

    for row in report["final_model_comparisons"]:
        lines.append(
            f"| {row['reference_model']} | {row['candidate_model']} " + render_comparison(row)
        )

    lines.extend(
        [
            "",
            "## Statistical methodology",
            "",
            "- Exact two-sided McNemar tests.",
            "- Paired percentile bootstrap confidence intervals.",
            "- Holm correction within each comparison family.",
            "- Confidence intervals are not multiplicity-adjusted.",
            "- Truncation subgroup comparisons are descriptive.",
            "- Correlations are descriptive measures of margin stability.",
            "- Nonsignificant results do not establish equivalence.",
            "- Pairing uses evaluation indices and shared selection identity.",
            "",
            "## Source artifacts",
            "",
        ]
    )

    for source in report["source_reports"]:
        lines.append(f"- `{source['path']}` — SHA-256: `{source['sha256']}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    """Generate paired analysis JSON and Markdown."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--iterations",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    paths = resolve_reports()

    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]

    analysis = build_paired_analysis(
        reports,
        iterations=args.iterations,
        seed=args.seed,
    )

    analysis["source_reports"] = [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in paths
    ]

    OUTPUT.mkdir(parents=True, exist_ok=True)

    json_path = OUTPUT / "paired_analysis.json"
    markdown_path = OUTPUT / "paired_analysis.md"

    json_path.write_text(
        json.dumps(
            analysis,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    markdown_path.write_text(
        render_markdown(analysis),
        encoding="utf-8",
    )

    print("Generated:", json_path)
    print("Generated:", markdown_path)

    print(
        "Context comparisons:",
        len(analysis["context_comparisons"]),
    )

    print(
        "Final model comparisons:",
        len(analysis["final_model_comparisons"]),
    )


if __name__ == "__main__":
    main()
