"""Descriptive analysis of recorded DPO validation curves."""

import math


def analyze(report):
    """Summarize a verified run without inferring checkpoint availability."""
    if report.get("passed") is not True:
        raise ValueError("Unverified diagnostics")
    config = report["configuration"]
    rows = report["curves"]["validation"]
    steps = list(range(config["eval_steps"], config["max_steps"] + 1, config["eval_steps"]))
    if not rows or [row["step"] for row in rows] != steps:
        raise ValueError("Incomplete or unordered validation curve")
    for row in rows:
        for key in ("loss", "reward_accuracy", "reward_margin"):
            if not math.isfinite(row[key]):
                raise ValueError("Nonfinite validation metric")
        if not 0 <= row["reward_accuracy"] <= 1:
            raise ValueError("Invalid accuracy")
    peak = max(row["reward_accuracy"] for row in rows)
    peaks = [row["step"] for row in rows if math.isclose(row["reward_accuracy"], peak)]
    final = rows[-1]
    if not math.isclose(final["reward_accuracy"], report["validation"]["reward_accuracy"]):
        raise ValueError("Final accuracy mismatch")
    lowest = min(rows, key=lambda row: row["loss"])
    return {
        "run_id": report["run_id"],
        "peak_accuracy": peak,
        "peak_steps": peaks,
        "final_accuracy": final["reward_accuracy"],
        "peak_to_final_pp": 100 * (peak - final["reward_accuracy"]),
        "minimum_loss": lowest["loss"],
        "minimum_loss_step": lowest["step"],
        "scheduled_peak_checkpoints": [s for s in peaks if s % config["save_steps"] == 0],
        "checkpoint_availability": "unverified",
        "validation_curve": rows,
        "training_curve": report["curves"]["training"],
        "gradient_curve": report["curves"]["gradients"],
        "stability": report["stability"],
    }
