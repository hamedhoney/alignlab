import math
from html import escape
from statistics import mean


def finite_number(value, name):
    """Validate a finite numeric metric."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid numeric metric: {name}")

    if not math.isfinite(value):
        raise ValueError(f"Nonfinite metric: {name}")

    return float(value)


def validate_report(report, preflight, experiment):
    """Validate SFT runtime results against the staged experiment."""
    if report.get("schema_version") != 1:
        raise ValueError("Unsupported training report schema")

    if report.get("experiment_type") != "profiled_sft_training":
        raise ValueError("Unexpected experiment type")

    if report.get("passed") is not True:
        raise ValueError("Training report failed")

    if preflight.get("passed") is not True:
        raise ValueError("Preflight failed")

    for artifact in (report, preflight):
        for key in ("run_id", "profile"):
            if artifact.get(key) != experiment[key]:
                raise ValueError(f"Experiment identity mismatch: {key}")

    if report["preflight"] != preflight:
        raise ValueError("Embedded preflight mismatch")

    config = experiment["configuration"]

    if report["configuration"] != config:
        raise ValueError("Training configuration mismatch")

    for key in ("training_examples", "validation_examples"):
        if preflight[key] != config[key]:
            raise ValueError(f"Dataset size mismatch: {key}")

    if preflight["trainable_parameters"] <= 0:
        raise ValueError("No trainable parameters")

    if report["global_step"] != report["expected_steps"]:
        raise ValueError("Incomplete training")

    if report["global_step"] != config["estimated_steps"]:
        raise ValueError("Unexpected optimizer step count")

    if preflight["configured_loss_scale"] != config["initial_loss_scale"]:
        raise ValueError("Initial loss scale mismatch")

    scale = finite_number(
        report["final_loss_scale"],
        "final_loss_scale",
    )

    if scale <= 0:
        raise ValueError("Invalid final loss scale")

    final = report["final_validation_metrics"]

    loss = finite_number(final["eval_loss"], "eval_loss")

    if loss < 0:
        raise ValueError("Negative validation loss")

    accuracy = finite_number(
        final["eval_mean_token_accuracy"],
        "eval_mean_token_accuracy",
    )

    if not 0 <= accuracy <= 1:
        raise ValueError("Invalid token accuracy")

    if not math.isclose(
        final["epoch"],
        config["num_train_epochs"],
        abs_tol=1e-6,
    ):
        raise ValueError("Incomplete training epochs")

    history = report["training_history"]

    if not isinstance(history, list) or not history:
        raise ValueError("Missing training history")

    previous_step = -1

    for entry in history:
        step = entry.get("step")

        if type(step) is not int:
            raise ValueError("Invalid history step")

        if not previous_step <= step <= report["global_step"]:
            raise ValueError("Invalid history step ordering")

        previous_step = step

        for key in (
            "loss",
            "eval_loss",
            "grad_norm",
            "learning_rate",
            "mean_token_accuracy",
            "eval_mean_token_accuracy",
            "train_runtime",
            "train_loss",
            "train_samples_per_second",
        ):
            if key in entry:
                value = finite_number(entry[key], key)

                if value < 0:
                    raise ValueError(f"Negative metric: {key}")

                if "accuracy" in key and value > 1:
                    raise ValueError(f"Invalid accuracy: {key}")


def extract_history(history):
    """Extract unique training and validation observations."""
    training = {}
    validation = {}
    gradients = {}
    learning_rates = {}

    for entry in history:
        step = entry["step"]

        if "loss" in entry:
            training[step] = {
                "step": step,
                "loss": float(entry["loss"]),
                "token_accuracy": entry.get("mean_token_accuracy"),
            }

        if "eval_loss" in entry:
            validation[step] = {
                "step": step,
                "loss": float(entry["eval_loss"]),
                "token_accuracy": entry.get("eval_mean_token_accuracy"),
            }

        if "grad_norm" in entry:
            gradients[step] = {
                "step": step,
                "norm": float(entry["grad_norm"]),
            }

        if "learning_rate" in entry:
            learning_rates[step] = {
                "step": step,
                "learning_rate": float(entry["learning_rate"]),
            }

    return {
        "training": [training[key] for key in sorted(training)],
        "validation": [validation[key] for key in sorted(validation)],
        "gradients": [gradients[key] for key in sorted(gradients)],
        "learning_rates": [learning_rates[key] for key in sorted(learning_rates)],
    }


def reduction_percent(initial, final):
    """Calculate percentage reduction."""
    if initial <= 0:
        return None

    return 100 * (initial - final) / initial


def analyze_sft(report, preflight, experiment):
    """Generate structured SFT training diagnostics."""
    validate_report(report, preflight, experiment)

    curves = extract_history(report["training_history"])

    training = curves["training"]
    validation = curves["validation"]
    gradients = curves["gradients"]

    if not training:
        raise ValueError("Missing logged training losses")

    if not validation:
        raise ValueError("Missing logged validation losses")

    if not gradients:
        raise ValueError("Missing logged gradient norms")

    final = report["final_validation_metrics"]

    if validation[-1]["step"] != report["global_step"]:
        raise ValueError("Missing final validation observation")

    if not math.isclose(
        validation[-1]["loss"],
        final["eval_loss"],
        rel_tol=1e-6,
    ):
        raise ValueError("Final validation loss mismatch")

    summaries = [entry for entry in report["training_history"] if "train_runtime" in entry]

    if len(summaries) != 1:
        raise ValueError("Expected one training runtime summary")

    summary = summaries[0]

    runtime = finite_number(
        summary["train_runtime"],
        "train_runtime",
    )

    if runtime <= 0:
        raise ValueError("Invalid training runtime")

    norms = [entry["norm"] for entry in gradients]

    threshold = experiment["configuration"]["max_grad_norm"]

    warnings = []

    if report["final_loss_scale"] < preflight["configured_loss_scale"]:
        warnings.append("FP16 loss scale decreased")

    if any(norm == 0 for norm in norms):
        warnings.append("Zero gradient norm observed")

    if validation[-1]["loss"] > validation[0]["loss"]:
        warnings.append("Validation loss increased")

    best = min(validation, key=lambda entry: entry["loss"])

    if validation[-1]["loss"] > best["loss"] * 1.02:
        warnings.append("Final validation loss exceeds best loss by over 2%")

    if final["eval_loss"] > 700:
        raise ValueError("Validation loss too large for perplexity")

    return {
        "schema_version": 1,
        "experiment_type": "sft_diagnostics",
        "run_id": report["run_id"],
        "profile": report["profile"],
        "configuration": experiment["configuration"],
        "training": {
            "examples": preflight["training_examples"],
            "validation_examples": preflight["validation_examples"],
            "trainable_parameters": preflight["trainable_parameters"],
            "optimizer_steps": report["global_step"],
            "epochs": final["epoch"],
            "average_loss": summary["train_loss"],
            "first_logged_loss": training[0]["loss"],
            "last_logged_loss": training[-1]["loss"],
            "logged_loss_reduction_percent": reduction_percent(
                training[0]["loss"],
                training[-1]["loss"],
            ),
        },
        "validation": {
            "first_logged_step": validation[0]["step"],
            "first_logged_loss": validation[0]["loss"],
            "final_loss": final["eval_loss"],
            "best_loss": best["loss"],
            "best_step": best["step"],
            "loss_reduction_percent": reduction_percent(
                validation[0]["loss"],
                final["eval_loss"],
            ),
            "token_accuracy": final["eval_mean_token_accuracy"],
            "perplexity": math.exp(final["eval_loss"]),
            "observations": len(validation),
        },
        "stability": {
            "logged_gradient_observations": len(norms),
            "minimum_gradient_norm": min(norms),
            "maximum_gradient_norm": max(norms),
            "mean_gradient_norm": mean(norms),
            "zero_gradient_observations": sum(norm == 0 for norm in norms),
            "nonfinite_logged_gradients": 0,
            "clipping_threshold": threshold,
            "above_clipping_threshold": sum(norm > threshold for norm in norms),
            "initial_loss_scale": preflight["configured_loss_scale"],
            "final_loss_scale": report["final_loss_scale"],
            "loss_scale_endpoints_match": (
                report["final_loss_scale"] == preflight["configured_loss_scale"]
            ),
        },
        "efficiency": {
            "runtime_seconds": runtime,
            "runtime_minutes": runtime / 60,
            "samples_per_second": summary["train_samples_per_second"],
            "optimizer_steps_per_second": (report["global_step"] / runtime),
            "reported_tokens": final.get("eval_num_tokens"),
            "total_flos": summary.get("total_flos"),
        },
        "curves": curves,
        "warnings": warnings,
        "limitations": [
            "Gradient diagnostics cover logged observations only.",
            "Loss-scale endpoints do not establish the full AMP history.",
            "First logged validation loss is not a pretraining baseline.",
            "Different validation splits cannot establish model ranking.",
            "Token accuracy does not measure instruction-following quality.",
        ],
        "passed": True,
    }


def render_markdown(diagnostics):
    """Generate a readable experiment report."""
    training = diagnostics["training"]
    validation = diagnostics["validation"]
    stability = diagnostics["stability"]
    efficiency = diagnostics["efficiency"]

    lines = [
        "# SFT Training Diagnostics",
        "",
        f"Experiment: `{diagnostics['run_id']}`",
        f"Profile: `{diagnostics['profile']}`",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Training examples | {training['examples']:,} |",
        f"| Validation examples | {training['validation_examples']:,} |",
        f"| Optimizer steps | {training['optimizer_steps']:,} |",
        f"| Average training loss | {training['average_loss']:.6f} |",
        f"| Final validation loss | {validation['final_loss']:.6f} |",
        f"| Best validation loss | {validation['best_loss']:.6f} |",
        f"| Token accuracy | {validation['token_accuracy']:.2%} |",
        f"| Perplexity | {validation['perplexity']:.4f} |",
        f"| Runtime (minutes) | {efficiency['runtime_minutes']:.2f} |",
        f"| Samples per second | {efficiency['samples_per_second']:.3f} |",
        f"| Initial FP16 scale | {stability['initial_loss_scale']} |",
        f"| Final FP16 scale | {stability['final_loss_scale']} |",
        "",
        "## Numerical stability",
        "",
        f"- Logged gradient observations: {stability['logged_gradient_observations']}",
        f"- Minimum gradient norm: {stability['minimum_gradient_norm']:.6f}",
        f"- Maximum gradient norm: {stability['maximum_gradient_norm']:.6f}",
        f"- Mean gradient norm: {stability['mean_gradient_norm']:.6f}",
        "",
        "## Warnings",
        "",
    ]

    if diagnostics["warnings"]:
        lines.extend(f"- {warning}" for warning in diagnostics["warnings"])
    else:
        lines.append("- None detected in recorded metrics.")

    lines.extend(["", "## Limitations", ""])

    lines.extend(f"- {item}" for item in diagnostics["limitations"])

    return "\n".join(lines) + "\n"


def render_svg(diagnostics):
    """Render training curves as a standalone SVG."""
    width = 900
    height = 760

    panels = [
        (
            "Training and validation loss",
            [
                ("Training", diagnostics["curves"]["training"], "loss", "#2563eb"),
                ("Validation", diagnostics["curves"]["validation"], "loss", "#dc2626"),
            ],
        ),
        (
            "Gradient norm",
            [
                ("Gradient norm", diagnostics["curves"]["gradients"], "norm", "#059669"),
            ],
        ),
        (
            "Learning rate",
            [
                (
                    "Learning rate",
                    diagnostics["curves"]["learning_rates"],
                    "learning_rate",
                    "#7c3aed",
                ),
            ],
        ),
    ]

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="#172033">',
        '<text x="30" y="32" font-size="22" font-weight="bold">AlignLab SFT Diagnostics</text>',
        (f'<text x="30" y="52" font-size="12">{escape(diagnostics["run_id"])}</text>'),
    ]

    for index, (title, series) in enumerate(panels):
        top = 75 + index * 225
        left = 90
        plot_width = 760
        plot_height = 155

        values = [point[key] for _, points, key, _ in series for point in points]

        if not values:
            continue

        minimum = min(values)
        maximum = max(values)

        span = maximum - minimum

        if span == 0:
            span = max(abs(maximum) * 0.1, 1e-9)

        lower = minimum - span * 0.05
        upper = maximum + span * 0.05

        max_step = diagnostics["training"]["optimizer_steps"]

        parts.append(
            f'<text x="30" y="{top}" font-size="15" font-weight="bold">{escape(title)}</text>'
        )

        for tick in range(5):
            fraction = tick / 4
            y = top + 15 + fraction * plot_height
            value = upper - fraction * (upper - lower)

            parts.append(
                f'<line x1="{left}" y1="{y:.2f}" '
                f'x2="{left + plot_width}" y2="{y:.2f}" '
                'stroke="#e2e8f0"/>'
            )

            parts.append(
                f'<text x="{left - 8}" y="{y + 4:.2f}" '
                f'font-size="10" text-anchor="end">{value:.4g}</text>'
            )

        for label, points, key, color in series:
            coordinates = []

            for point in points:
                x = left + point["step"] / max_step * plot_width

                y = top + 15 + (upper - point[key]) / (upper - lower) * plot_height

                coordinates.append(f"{x:.2f},{y:.2f}")

                parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.5" fill="{color}"/>')

            joined = " ".join(coordinates)

            parts.append(
                f'<polyline points="{joined}" fill="none" stroke="{color}" stroke-width="2"/>'
            )

            legend_x = 100 + 150 * series.index((label, points, key, color))

            parts.append(
                f'<text x="{legend_x}" y="{top + 198}" '
                f'font-size="12" fill="{color}">{escape(label)}</text>'
            )

        parts.append(
            f'<text x="{left + plot_width / 2}" '
            f'y="{top + 184}" font-size="11" text-anchor="middle">'
            "Optimizer step</text>"
        )

    parts.extend(["</g>", "</svg>"])

    return "\n".join(parts) + "\n"
