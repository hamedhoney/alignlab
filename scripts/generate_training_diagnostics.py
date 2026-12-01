import argparse
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape

from alignlab.training_diagnostics import build_training_diagnostics

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/training-diagnostics"

PANELS = (
    (
        "Training and validation loss",
        ("loss", "eval_loss"),
    ),
    (
        "Implicit reward separation",
        ("rewards/chosen", "rewards/rejected"),
    ),
    (
        "Training and validation reward margins",
        ("rewards/margins", "eval_rewards/margins"),
    ),
    (
        "Implicit reward accuracy",
        ("rewards/accuracies", "eval_rewards/accuracies"),
    ),
    (
        "Gradient norm",
        ("grad_norm",),
    ),
    (
        "Learning rate",
        ("learning_rate",),
    ),
)

COLORS = ("#2563eb", "#0d9488", "#d97706")


def format_number(value) -> str:
    """Format an optional diagnostic statistic."""
    if value is None:
        return "N/A"

    return f"{value:.6g}"


def render_markdown(report: dict) -> str:
    """Render a training diagnostics report."""
    status = "PASS" if report["passed"] else "FAIL"

    lines = [
        "# DPO Training Diagnostics",
        "",
        f"- Runtime audit: **{status}**",
        f"- Optimizer steps: {report['global_step']}",
        "",
        "## Runtime checks",
        "",
        "| Check | Status |",
        "|---|---|",
    ]

    for name, passed in report["runtime_checks"].items():
        result = "PASS" if passed else "FAIL"
        lines.append(f"| {name} | {result} |")

    lines.extend(
        [
            "",
            "## Learning curves",
            "",
            "![DPO learning curves](learning_curves.svg)",
            "",
            "## Metric summaries",
            "",
            "| Metric | Initial | Final | Change | Observations |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for metric, summary in report["metric_summaries"].items():
        if summary is None:
            continue

        lines.append(
            f"| {metric} "
            f"| {format_number(summary['initial'])} "
            f"| {format_number(summary['final'])} "
            f"| {format_number(summary['change'])} "
            f"| {summary['observations']} |"
        )

    lines.extend(
        [
            "",
            "## Gradient diagnostics",
            "",
            "| Metric | Value |",
            "|---|---:|",
        ]
    )

    for key, value in report["gradient_summary"].items():
        lines.append(f"| {key} | {value} |")

    lines.extend(
        [
            "",
            "## Adapter parameter updates",
            "",
            "| Metric | Policy | Reference |",
            "|---|---:|---:|",
        ]
    )

    updates = report["weight_updates"]
    policy = updates.get("policy", {})
    reference = updates.get("reference", {})

    for key in (
        "changed_elements",
        "changed_fraction",
        "update_l2_norm",
        "relative_update_norm",
        "maximum_absolute_update",
    ):
        lines.append(
            f"| {key} | {format_number(policy.get(key))} | {format_number(reference.get(key))} |"
        )

    lines.extend(["", "## Diagnostic warnings", ""])

    if not report["warnings"]:
        lines.append("No diagnostic warnings were generated.")

    for warning in report["warnings"]:
        severity = warning["severity"].upper()
        lines.append(f"- **{severity}:** {warning['message']}")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Logged initial values may occur after optimization begins.",
            "Diagnostic warnings are heuristic, not statistical tests.",
            "Implicit reward accuracy is not held-out preference accuracy.",
            "Successful optimization does not establish improved generation quality.",
            "",
            "## Source artifact",
            "",
            f"- File: `{report['source_file']}`",
            f"- SHA-256: `{report['source_sha256']}`",
        ]
    )

    return "\n".join(lines) + "\n"


def render_panel(
    title: str,
    metrics: tuple,
    series: dict,
    x: int,
    y: int,
) -> list[str]:
    """Render a single SVG learning-curve panel."""
    width = 560
    height = 250

    left = 65
    right = 535
    top = 50
    bottom = 185

    available = [(metric, series[metric]) for metric in metrics if series.get(metric)]

    parts = [
        f'<g transform="translate({x},{y})">',
        f'<rect width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="18" y="26" font-size="15" font-weight="bold">{escape(title)}</text>',
    ]

    if not available:
        parts.extend(
            [
                '<text x="280" y="130" text-anchor="middle" '
                'fill="#64748b" font-size="13">'
                "No recorded observations</text>",
                "</g>",
            ]
        )

        return parts

    points = [point for _, observations in available for point in observations]

    min_step = min(point["step"] for point in points)
    max_step = max(point["step"] for point in points)

    minimum = min(point["value"] for point in points)
    maximum = max(point["value"] for point in points)

    if minimum == maximum:
        padding = max(abs(minimum) * 0.05, 1e-8)
        minimum -= padding
        maximum += padding
    else:
        padding = (maximum - minimum) * 0.05
        minimum -= padding
        maximum += padding

    def px(step):
        if min_step == max_step:
            return (left + right) / 2

        return left + ((step - min_step) / (max_step - min_step) * (right - left))

    def py(value):
        return bottom - ((value - minimum) / (maximum - minimum) * (bottom - top))

    for index in range(5):
        value = minimum + (maximum - minimum) * index / 4
        position = py(value)

        parts.extend(
            [
                f'<line x1="{left}" y1="{position:.2f}" '
                f'x2="{right}" y2="{position:.2f}" '
                'stroke="#e2e8f0"/>',
                f'<text x="{left - 7}" y="{position + 4:.2f}" '
                'font-size="10" text-anchor="end">'
                f"{value:.3g}</text>",
            ]
        )

    for index, (metric, observations) in enumerate(available):
        color = COLORS[index % len(COLORS)]

        coordinates = " ".join(
            f"{px(point['step']):.2f},{py(point['value']):.2f}" for point in observations
        )

        parts.append(
            f'<polyline points="{coordinates}" stroke="{color}" stroke-width="2" fill="none"/>'
        )

        for point in observations:
            parts.append(
                f'<circle cx="{px(point["step"]):.2f}" '
                f'cy="{py(point["value"]):.2f}" '
                f'r="2" fill="{color}"/>'
            )

        legend_y = 220 + index * 15

        parts.extend(
            [
                f'<rect x="65" y="{legend_y - 8}" width="10" height="10" fill="{color}"/>',
                f'<text x="82" y="{legend_y}" font-size="11">{escape(metric)}</text>',
            ]
        )

    for step in sorted({min_step, max_step}):
        parts.append(
            f'<text x="{px(step):.2f}" y="202" font-size="10" text-anchor="middle">{step}</text>'
        )

    parts.append("</g>")

    return parts


def render_svg(report: dict) -> str:
    """Render all learning curves in one SVG."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="880" viewBox="0 0 1180 880">',
        '<rect width="1180" height="880" fill="#f8fafc"/>',
        '<g font-family="Arial, sans-serif" fill="#172033">',
        '<text x="20" y="32" font-size="23" font-weight="bold">'
        "AlignLab DPO Training Diagnostics</text>",
        '<text x="20" y="54" font-size="12">Horizontal axes: optimizer step</text>',
    ]

    series = report["metric_series"]

    for index, (title, metrics) in enumerate(PANELS):
        x = 20 + (index % 2) * 580
        y = 75 + (index // 2) * 265

        parts.extend(
            render_panel(
                title,
                metrics,
                series,
                x,
                y,
            )
        )

    parts.extend(["</g>", "</svg>"])

    return "\n".join(parts) + "\n"


def main() -> int:
    """Generate training diagnostic artifacts."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audit",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
    )

    args = parser.parse_args()

    source = args.audit.read_bytes()
    audit = json.loads(source)

    report = build_training_diagnostics(audit)

    report["source_file"] = args.audit.name
    report["source_sha256"] = hashlib.sha256(source).hexdigest()

    args.output.mkdir(parents=True, exist_ok=True)

    artifacts = {
        "diagnostics.json": (json.dumps(report, indent=2, allow_nan=False) + "\n"),
        "diagnostics.md": render_markdown(report),
        "learning_curves.svg": render_svg(report),
    }

    for filename, content in artifacts.items():
        path = args.output / filename

        path.write_text(
            content,
            encoding="utf-8",
        )

        print("Generated:", path)

    print("Runtime audit passed:", report["passed"])
    print("Diagnostic warnings:", len(report["warnings"]))

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
