import math
from statistics import mean, median
from typing import Any

METRICS = (
    "loss",
    "eval_loss",
    "learning_rate",
    "grad_norm",
    "rewards/chosen",
    "rewards/rejected",
    "rewards/margins",
    "rewards/accuracies",
    "logps/chosen",
    "logps/rejected",
    "eval_rewards/chosen",
    "eval_rewards/rejected",
    "eval_rewards/margins",
    "eval_rewards/accuracies",
    "eval_logps/chosen",
    "eval_logps/rejected",
)


def finite_number(value: Any) -> bool:
    """Return whether a value is a finite numeric observation."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def extract_series(
    history: list[dict],
    metric: str,
) -> list[dict]:
    """Extract ordered observations for a training metric."""
    points = {}

    for entry in history:
        if metric not in entry:
            continue

        step = entry.get("step")
        value = entry[metric]

        if type(step) is not int or step < 0:
            raise ValueError(f"Invalid step for metric: {metric}")

        if not finite_number(value):
            raise ValueError(f"Nonfinite training metric: {metric}")

        points[step] = float(value)

    return [{"step": step, "value": value} for step, value in sorted(points.items())]


def summarize_series(points: list[dict]) -> dict | None:
    """Summarize a learning curve."""
    if not points:
        return None

    values = [point["value"] for point in points]

    initial = values[0]
    final = values[-1]
    change = final - initial

    return {
        "observations": len(values),
        "initial": initial,
        "final": final,
        "minimum": min(values),
        "maximum": max(values),
        "mean": mean(values),
        "median": median(values),
        "change": change,
        "relative_change": (change / abs(initial) if initial != 0 else None),
        "initial_step": points[0]["step"],
        "final_step": points[-1]["step"],
    }


def summarize_gradients(history: list[dict]) -> dict:
    """Summarize optimizer-step gradient diagnostics."""
    norms = []
    failed_steps = []
    nonfinite_steps = []
    zero_steps = []

    for entry in history:
        step = entry["step"]
        norm = entry["global_gradient_norm"]

        if not finite_number(norm) or norm < 0:
            nonfinite_steps.append(step)
        else:
            norms.append(float(norm))

            if norm == 0:
                zero_steps.append(step)

        if entry.get("nonfinite_gradient_tensors", 0) > 0:
            nonfinite_steps.append(step)

        if not entry.get("passed", False):
            failed_steps.append(step)

    return {
        "recorded_steps": len(history),
        "minimum_norm": min(norms) if norms else None,
        "maximum_norm": max(norms) if norms else None,
        "mean_norm": mean(norms) if norms else None,
        "median_norm": median(norms) if norms else None,
        "zero_gradient_steps": sorted(set(zero_steps)),
        "nonfinite_gradient_steps": sorted(set(nonfinite_steps)),
        "failed_steps": sorted(set(failed_steps)),
        "passed": bool(history) and not failed_steps and not nonfinite_steps and not zero_steps,
    }


def diagnose_training(
    summaries: dict,
    gradients: dict,
    updates: dict,
) -> list[dict]:
    """Generate descriptive warnings about training behavior."""
    warnings = []

    def add(code: str, severity: str, message: str) -> None:
        warnings.append(
            {
                "code": code,
                "severity": severity,
                "message": message,
            }
        )

    if not gradients["recorded_steps"]:
        add(
            "missing_gradients",
            "error",
            "No optimizer-step gradient observations were recorded.",
        )

    elif not gradients["passed"]:
        add(
            "gradient_failure",
            "error",
            "One or more gradient diagnostics failed.",
        )

    if not updates.get("policy_updated", False):
        add(
            "unchanged_policy",
            "error",
            "The trainable policy adapter did not change.",
        )

    if not updates.get("reference_unchanged", False):
        add(
            "reference_changed",
            "error",
            "Reference adapter immutability was not established.",
        )

    loss = summaries.get("loss")
    validation = summaries.get("eval_loss")
    rewards = summaries.get("rewards/margins")
    eval_rewards = summaries.get("eval_rewards/margins")

    if loss is None:
        add(
            "missing_training_loss",
            "warning",
            "Training loss was not recorded.",
        )

    elif loss["observations"] >= 3 and loss["change"] >= 0:
        add(
            "nondecreasing_loss",
            "warning",
            "Final logged training loss did not decrease.",
        )

    if validation is None:
        add(
            "missing_validation_loss",
            "warning",
            "Validation loss was not recorded.",
        )

    if (
        loss
        and validation
        and loss["observations"] >= 3
        and validation["observations"] >= 3
        and loss["change"] < 0
        and validation["change"] > 0
    ):
        add(
            "possible_overfitting",
            "warning",
            "Training loss decreased while validation loss increased.",
        )

    if rewards is None:
        add(
            "missing_reward_margins",
            "warning",
            "Training reward margins were not recorded.",
        )

    elif rewards["observations"] >= 3 and rewards["change"] <= 0:
        add(
            "weak_reward_separation",
            "warning",
            "Logged training reward margins did not increase.",
        )

    if eval_rewards and eval_rewards["observations"] >= 3 and eval_rewards["change"] < 0:
        add(
            "declining_validation_rewards",
            "warning",
            "Validation reward margins declined.",
        )

    policy = updates.get("policy", {})
    relative_update = policy.get("relative_update_norm")

    if finite_number(relative_update) and relative_update < 1e-5:
        add(
            "small_parameter_update",
            "info",
            "Relative adapter update norm is below the diagnostic threshold.",
        )

    return warnings


def build_training_diagnostics(audit: dict) -> dict:
    """Build a complete training diagnostics report."""
    if audit.get("schema_version") != 1:
        raise ValueError("Unsupported training audit schema")

    history = audit["training_history"]

    series = {metric: extract_series(history, metric) for metric in METRICS}

    summaries = {metric: summarize_series(points) for metric, points in series.items()}

    gradients = summarize_gradients(audit["gradients"])
    updates = audit["updates"]

    warnings = diagnose_training(
        summaries,
        gradients,
        updates,
    )

    runtime_checks = {
        "initialization": audit.get("initialization", {}).get("passed", False),
        "trainability": audit.get("trainability", {}).get("passed", False),
        "optimizer": audit.get("optimizer", {}).get("passed", False),
        "reference": audit.get("reference", {}).get("passed", False),
        "gradients": gradients["passed"],
        "policy_updated": updates.get("policy_updated", False),
        "reference_unchanged": updates.get("reference_unchanged", False),
    }

    return {
        "schema_version": 1,
        "analysis_type": "dpo_training_diagnostics",
        "global_step": audit["global_step"],
        "runtime_checks": runtime_checks,
        "metric_series": series,
        "metric_summaries": summaries,
        "gradient_summary": gradients,
        "weight_updates": updates,
        "warnings": warnings,
        "passed": (
            audit.get("passed", False)
            and all(runtime_checks.values())
            and not any(item["severity"] == "error" for item in warnings)
        ),
    }
