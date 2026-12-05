"""Compare the verified baseline and extended training budgets."""

import argparse
from pathlib import Path

from collect_frozen_dpo_results import build_inventory, load_json, require_equal, save_json


def compare(baseline, extended, output):
    """Compare only compatible, verified training reports."""
    rows = []
    experiments = []
    for directory, steps in ((baseline, 200), (extended, 500)):
        require_equal(
            build_inventory(directory),
            load_json(directory / "artifact_inventory.json"),
            "inventory",
        )
        report = load_json(directory / "collection_report.json")
        for key in ("passed", "runtime_verified", "training_completed"):
            require_equal(report[key], True, key)
        require_equal(report["optimizer_steps"], steps, "steps")
        experiments.append(load_json(directory / "experiment.json"))
        rows.append(
            {
                key: report[key]
                for key in (
                    "run_id",
                    "optimizer_steps",
                    "reward_accuracy",
                    "reward_margin",
                    "runtime_seconds",
                )
            }
        )
    a, b = experiments
    for key in ("parent", "parent_id", "dataset_selection"):
        require_equal(a[key], b[key], key)
    require_equal(
        {k: v for k, v in a["configuration"].items() if k != "max_steps"},
        {k: v for k, v in b["configuration"].items() if k != "max_steps"},
        "configuration",
    )
    result = {
        "schema_version": 1,
        "experiment_type": "dpo_duration_comparison",
        "runs": rows,
        "accuracy_change_pp": 100 * (rows[1]["reward_accuracy"] - rows[0]["reward_accuracy"]),
        "limitations": [
            "Single seed; descriptive comparison only.",
            "Training budget changes the learning-rate schedule.",
            "Held-out benchmark not used.",
        ],
        "passed": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "comparison.json", result)
    lines = [
        "# DPO training duration comparison",
        "",
        "| Steps | Reward accuracy | Reward margin | Minutes |",
        "|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['optimizer_steps']} | "
            f"{row['reward_accuracy']:.2%} | "
            f"{row['reward_margin']:.4f} | "
            f"{row['runtime_seconds'] / 60:.2f} |"
        )
    lines.extend(
        [
            "",
            f"Accuracy change: {result['accuracy_change_pp']:+.2f} percentage points.",
            "",
            *result["limitations"],
        ]
    )
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(output / "artifact_inventory.json", build_inventory(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "extended", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    compare(**vars(parser.parse_args()))
