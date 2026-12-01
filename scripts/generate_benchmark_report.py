import argparse
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape

from alignlab.evaluation.reporting import build_benchmark_report

ROOT = Path(__file__).resolve().parents[1]

LATEST = ROOT / "results/three-way/latest.json"
OUTPUT = ROOT / "results/benchmarks"


def percentage(value: float | None) -> str:
    """Format an optional proportion."""
    if value is None:
        return "N/A"

    return f"{100 * value:.2f}%"


def markdown_value(value) -> str:
    """Escape text for Markdown table cells."""
    return str(value).replace("|", r"\|").replace("\n", " ")


def load_latest_report() -> tuple[dict, Path]:
    """Resolve the repository's latest evaluation pointer."""
    pointer = json.loads(LATEST.read_text(encoding="utf-8"))

    path = (ROOT / pointer["report_path"]).resolve()
    results_root = (ROOT / "results/three-way").resolve()

    if not path.is_relative_to(results_root):
        raise ValueError("Evaluation pointer escapes results directory")

    report = json.loads(path.read_text(encoding="utf-8"))

    return report, path


def render_markdown(report: dict) -> str:
    """Render a human-readable benchmark report."""
    lines = [
        "# AlignLab Benchmark Leaderboard",
        "",
        "Automatically generated from the latest evaluation report.",
        "",
        f"- Evaluation run: `{report['run_id']}`",
        f"- Dataset: `{report['dataset']}`",
        f"- Evaluation examples: {report['examples']}",
        f"- Evaluation schema: {report['source_evaluation_schema']}",
        f"- Model lineage: `{report['lineage_status']}`",
        "",
        "## Preference ranking",
        "",
        "| Rank | Model | Accuracy | 95% CI | Mean margin |",
        "|---:|---|---:|---:|---:|",
    ]

    for row in report["leaderboard"]:
        lower = percentage(row["accuracy_ci_lower"])
        upper = percentage(row["accuracy_ci_upper"])

        lines.append(
            f"| {row['rank']} "
            f"| {markdown_value(row['label'])} "
            f"| {percentage(row['accuracy'])} "
            f"| {lower}–{upper} "
            f"| {row['mean_margin']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Paired statistical comparisons",
            "",
            "| Reference | Candidate | Delta (pp) | 95% CI (pp) | Adjusted p |",
            "|---|---|---:|---:|---:|",
        ]
    )

    for row in report["comparisons"]:
        difference = 100 * row["accuracy_difference"]
        lower = 100 * row["difference_ci_lower"]
        upper = 100 * row["difference_ci_upper"]

        lines.append(
            f"| {row['reference']} "
            f"| {row['candidate']} "
            f"| {difference:+.2f} "
            f"| {lower:+.2f} to {upper:+.2f} "
            f"| {row['adjusted_p_value']:.4f} |"
        )

    lines.extend(
        [
            "",
            "Accuracy intervals use the Wilson method.",
            "Paired differences use percentile bootstrap intervals.",
            "McNemar p-values are adjusted using Holm correction.",
            "",
            "## Preference-margin distributions",
            "",
            "![Preference margins](preference_margins.svg)",
            "",
            "## Truncation diagnostics",
            "",
            "| Model | Truncated | Untruncated N | Clean accuracy |",
            "|---|---:|---:|---:|",
        ]
    )

    for row in report["leaderboard"]:
        count = row["untruncated_examples"]

        lines.append(
            f"| {row['label']} "
            f"| {percentage(row['truncation_rate'])} "
            f"| {count if count is not None else 'N/A'} "
            f"| {percentage(row['untruncated_accuracy'])} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Preference accuracy measures whether the chosen response "
            "receives a higher likelihood score than the rejected response.",
            "",
            "These results do not independently establish generation "
            "quality, reasoning ability, or safety.",
            "",
            "A nonsignificant difference does not establish equivalence.",
            "",
            "Results from different evaluation protocols should not "
            "be compared without controlling for protocol changes.",
            "",
            "## Source artifact",
            "",
            f"- Report: `{report['source_report']}`",
            f"- SHA-256: `{report['source_sha256']}`",
            "",
        ]
    )

    return "\n".join(lines)


def render_svg(report: dict) -> str:
    """Render preference-margin box plots without plotting dependencies."""
    rows = report["leaderboard"]

    minimum = min(
        0.0,
        *(row["margin_q05"] for row in rows),
    )

    maximum = max(
        0.0,
        *(row["margin_q95"] for row in rows),
    )

    if maximum == minimum:
        maximum = minimum + 1

    padding = (maximum - minimum) * 0.08

    minimum -= padding
    maximum += padding

    left = 220
    right = 730

    def position(value):
        return left + ((value - minimum) / (maximum - minimum) * (right - left))

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="780" height="320" viewBox="0 0 780 320">',
        '<rect width="780" height="320" fill="#ffffff" rx="12"/>',
        '<g font-family="Arial, sans-serif" fill="#172033">',
        '<text x="24" y="34" font-size="20" font-weight="bold">'
        "Preference-margin distributions</text>",
        '<text x="24" y="55" font-size="12">'
        "Boxes: Q25–Q75 · Whiskers: Q05–Q95 · Line: median</text>",
    ]

    for index in range(6):
        value = minimum + (maximum - minimum) * index / 5

        x = position(value)

        parts.extend(
            [
                f'<line x1="{x:.2f}" y1="75" x2="{x:.2f}" y2="255" stroke="#e2e8f0"/>',
                f'<text x="{x:.2f}" y="275" font-size="11" text-anchor="middle">{value:.2f}</text>',
            ]
        )

    zero = position(0)

    parts.append(
        f'<line x1="{zero:.2f}" y1="75" '
        f'x2="{zero:.2f}" y2="255" '
        'stroke="#dc2626" stroke-dasharray="4 4"/>'
    )

    colors = {
        "base": "#64748b",
        "sft": "#2563eb",
        "dpo": "#0d9488",
    }

    for index, row in enumerate(rows):
        y = 110 + index * 60

        color = colors.get(row["model"], "#64748b")

        q05 = position(row["margin_q05"])
        q25 = position(row["margin_q25"])
        q50 = position(row["median_margin"])
        q75 = position(row["margin_q75"])
        q95 = position(row["margin_q95"])

        label = escape(row["label"])

        parts.extend(
            [
                f'<text x="24" y="{y + 4}" font-size="13">{label}</text>',
                f'<line x1="{q05:.2f}" y1="{y}" '
                f'x2="{q95:.2f}" y2="{y}" '
                f'stroke="{color}" stroke-width="2"/>',
                f'<rect x="{q25:.2f}" y="{y - 14}" '
                f'width="{max(q75 - q25, 1):.2f}" height="28" '
                f'fill="{color}" fill-opacity="0.2" '
                f'stroke="{color}" rx="3"/>',
                f'<line x1="{q50:.2f}" y1="{y - 14}" '
                f'x2="{q50:.2f}" y2="{y + 14}" '
                f'stroke="{color}" stroke-width="3"/>',
            ]
        )

        for x in (q05, q95):
            parts.append(
                f'<line x1="{x:.2f}" y1="{y - 6}" x2="{x:.2f}" y2="{y + 6}" stroke="{color}"/>'
            )

    parts.extend(
        [
            '<text x="475" y="302" text-anchor="middle" '
            'font-size="12">Chosen minus rejected log probability</text>',
            "</g>",
            "</svg>",
        ]
    )

    return "\n".join(parts) + "\n"


def main() -> None:
    """Generate benchmark artifacts."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--iterations",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
    )

    args = parser.parse_args()

    source, path = load_latest_report()

    report = build_benchmark_report(
        source,
        iterations=args.iterations,
    )

    report["source_report"] = path.relative_to(ROOT).as_posix()

    report["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    args.output.mkdir(parents=True, exist_ok=True)

    artifacts = {
        "leaderboard.json": (json.dumps(report, indent=2, allow_nan=False) + "\n"),
        "leaderboard.md": render_markdown(report),
        "preference_margins.svg": render_svg(report),
    }

    for filename, content in artifacts.items():
        destination = args.output / filename

        destination.write_text(
            content,
            encoding="utf-8",
        )

        print(f"Generated: {destination}")


if __name__ == "__main__":
    main()
