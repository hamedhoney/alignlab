"""Aggregate three verified runs on the same frozen validation set."""

import argparse
import statistics
from pathlib import Path

from collect_frozen_dpo_results import build_inventory, load_json, require_equal, save_json


def compare(directories, output):
    rows = []
    reference = None
    for directory, seed in zip(directories, (42, 123, 456), strict=True):
        require_equal(
            build_inventory(directory),
            load_json(directory / "artifact_inventory.json"),
            "inventory",
        )
        exp = load_json(directory / "experiment.json")
        report = load_json(directory / "collection_report.json")
        for key in ("passed", "runtime_verified", "training_completed"):
            if report.get(key) is not True:
                raise ValueError(f"Unverified run: {key}")
        require_equal(exp["run_id"], report["run_id"], "run")
        require_equal(exp["configuration"]["seed"], seed, "seed")
        require_equal(report["optimizer_steps"], 200, "steps")
        identity = (
            exp["parent"],
            exp["dataset_selection"],
            {k: v for k, v in exp["configuration"].items() if k != "seed"},
        )
        if reference is None:
            reference = identity
        else:
            require_equal(identity, reference, "replication compatibility")
        rows.append(
            {
                "seed": seed,
                **{
                    k: report[k]
                    for k in ("run_id", "reward_accuracy", "reward_margin", "runtime_seconds")
                },
            }
        )
    values = [100 * row["reward_accuracy"] for row in rows]
    result = {
        "schema_version": 1,
        "experiment_type": "dpo_seed_comparison",
        "runs": rows,
        "mean_accuracy_percent": statistics.mean(values),
        "sample_sd_pp": statistics.stdev(values),
        "min_accuracy_percent": min(values),
        "max_accuracy_percent": max(values),
        "passed": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "comparison.json", result)
    lines = [
        "# DPO seed comparison",
        "",
        "| Seed | Accuracy | Margin | Minutes |",
        "|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['seed']} | {row['reward_accuracy']:.2%} | "
            f"{row['reward_margin']:.4f} | {row['runtime_seconds'] / 60:.2f} |"
        )
    lines += [
        "",
        f"Mean accuracy: {result['mean_accuracy_percent']:.2f}%",
        f"Sample SD: {result['sample_sd_pp']:.2f} pp",
        "",
        "Three seeds on a shared validation set; descriptive variability only.",
        "Held-out benchmark not used.",
    ]
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(output / "artifact_inventory.json", build_inventory(output))
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "seed123", "seed456", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    compare([args.baseline, args.seed123, args.seed456], args.output)
