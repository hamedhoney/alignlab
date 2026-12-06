"""Analyze the collected baseline and extended DPO runs offline."""

import argparse
import json
from pathlib import Path

from collect_frozen_dpo_results import build_inventory, load_json, require_equal

from alignlab.evaluation.dpo_dynamics import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "extended", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    summaries = []
    experiments = []
    for directory, steps in ((args.baseline, 200), (args.extended, 500)):
        require_equal(
            build_inventory(directory),
            load_json(directory / "artifact_inventory.json"),
            "inventory",
        )
        collection = load_json(directory / "collection_report.json")
        report = load_json(directory / "diagnostics.json")
        experiment = load_json(directory / "experiment.json")
        for key in ("passed", "runtime_verified", "training_completed"):
            require_equal(collection[key], True, key)
        for key in ("run_id", "experiment_fingerprint", "selection_fingerprint"):
            require_equal(collection[key], report[key], key)
        require_equal(collection["optimizer_steps"], steps, "steps")
        require_equal(report["configuration"], experiment["configuration"], "configuration")
        require_equal(report["configuration"]["max_steps"], steps, "steps")
        summaries.append(analyze(report))
        experiments.append(experiment)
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
        "experiment_type": "dpo_training_dynamics",
        "runs": summaries,
        "limitations": [
            "Single seed; descriptive only.",
            "Training budget changes the learning-rate schedule.",
            "Scheduled checkpoints are not evidence of retained weights.",
            "Held-out benchmark not used.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "dynamics.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# DPO training dynamics",
        "",
        "| Run | Peak | Steps | Final | Decline (pp) |",
        "|---|---:|---|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['run_id']} | {row['peak_accuracy']:.2%} | {row['peak_steps']} | "
            f"{row['final_accuracy']:.2%} | {row['peak_to_final_pp']:.2f} |"
        )
    lines.extend(["", *result["limitations"]])
    markdown = "\n".join(lines) + "\n"
    (args.output / "dynamics.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
