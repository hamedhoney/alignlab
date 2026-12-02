import argparse
import json
from pathlib import Path

from collect_sft_results import build_inventory

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/sft-training"


def load_json(path):
    """Load a JSON report."""
    return json.loads(path.read_text(encoding="utf-8"))


def collect_profiles(results):
    """Load verified diagnostics from all experiment directories."""
    experiments = []

    for path in sorted(results.glob("*/*/diagnostics.json")):
        directory = path.parent

        inventory = load_json(directory / "artifact_inventory.json")

        if build_inventory(directory) != inventory:
            raise RuntimeError(f"Artifact integrity failed: {directory}")

        report = load_json(path)

        if report.get("passed") is not True:
            raise RuntimeError(f"Invalid diagnostics: {path}")

        if report["run_id"] != directory.name:
            raise RuntimeError("Experiment directory mismatch")

        if report["profile"] != directory.parent.name:
            raise RuntimeError("Profile directory mismatch")

        training = report["training"]
        validation = report["validation"]
        efficiency = report["efficiency"]
        stability = report["stability"]

        experiments.append(
            {
                "run_id": report["run_id"],
                "profile": report["profile"],
                "training_examples": training["examples"],
                "validation_examples": training["validation_examples"],
                "optimizer_steps": training["optimizer_steps"],
                "training_loss": training["average_loss"],
                "validation_loss": validation["final_loss"],
                "validation_token_accuracy": validation["token_accuracy"],
                "perplexity": validation["perplexity"],
                "runtime_seconds": efficiency["runtime_seconds"],
                "runtime_minutes": efficiency["runtime_minutes"],
                "samples_per_second": efficiency["samples_per_second"],
                "initial_loss_scale": stability["initial_loss_scale"],
                "final_loss_scale": stability["final_loss_scale"],
                "warnings": report["warnings"],
                "report_path": path.relative_to(results).as_posix(),
            }
        )

    return sorted(
        experiments,
        key=lambda item: (
            item["training_examples"],
            item["run_id"],
        ),
    )


def compare(results):
    """Generate a descriptive cross-profile comparison."""
    experiments = collect_profiles(results)

    if not experiments:
        raise RuntimeError("No collected SFT experiments")

    return {
        "schema_version": 1,
        "experiment_type": "sft_profile_comparison",
        "experiment_count": len(experiments),
        "profiles": sorted({item["profile"] for item in experiments}),
        "experiments": experiments,
        "total_training_runtime_seconds": sum(item["runtime_seconds"] for item in experiments),
        "model_quality_ranking": None,
        "limitations": [
            "Validation datasets differ across profiles.",
            "Loss and token accuracy are descriptive, not a model ranking.",
            "Independent evaluation on a common held-out benchmark is required.",
        ],
    }


def render_markdown(comparison):
    """Render the profile comparison."""
    lines = [
        "# AlignLab SFT Experiment Comparison",
        "",
        "| Profile | Examples | Steps | Validation loss | Accuracy | Runtime |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for item in comparison["experiments"]:
        lines.append(
            f"| {item['profile']} "
            f"| {item['training_examples']:,} "
            f"| {item['optimizer_steps']:,} "
            f"| {item['validation_loss']:.4f} "
            f"| {item['validation_token_accuracy']:.2%} "
            f"| {item['runtime_minutes']:.2f} min |"
        )

    lines.extend(["", "## Limitations", ""])

    lines.extend(f"- {item}" for item in comparison["limitations"])

    return "\n".join(lines) + "\n"


def main():
    """Generate comparison artifacts."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS,
    )

    args = parser.parse_args()

    comparison = compare(args.results)

    (args.results / "comparison.json").write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    markdown = render_markdown(comparison)

    (args.results / "comparison.md").write_text(
        markdown,
        encoding="utf-8",
    )

    print(markdown)


if __name__ == "__main__":
    main()
