import argparse
import json
from pathlib import Path

from alignlab.evaluation.dpo_sweep import DPOSweep
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]

CONFIG = ROOT / "configs/dpo-sweep.json"
REGISTRY = ROOT / "configs/model-registry.json"


def print_json(payload):
    """Print structured JSON."""
    print(json.dumps(payload, indent=2, allow_nan=False))


def render_markdown(plan):
    """Render a readable sweep plan."""
    lines = [
        "# AlignLab DPO Sweep Plan",
        "",
        f"Parent: `{plan['parent_id']}`",
        f"Parent status: `{plan['parent_status']}`",
        f"Parent ready: `{plan['parent_ready']}`",
        "",
        "| Trial | Learning rate | Beta | Steps | Estimated minutes |",
        "|---|---:|---:|---:|---:|",
    ]

    for trial in plan["trials"]:
        config = trial["configuration"]

        lines.append(
            f"| {trial['trial_id']} "
            f"| {config['learning_rate']:.1e} "
            f"| {config['beta']:.2f} "
            f"| {config['max_steps']} "
            f"| {trial['estimated_runtime_seconds'] / 60:.2f} |"
        )

    lines.extend(
        [
            "",
            f"Estimated GPU hours: {plan['estimated_total_gpu_hours']:.2f}",
            "",
            "## Selection protocol",
            "",
            "- Select using validation preference metrics.",
            "- Require successful runtime integrity audits.",
            "- Reserve the held-out benchmark for final evaluation.",
            "- Do not rank trials by raw DPO loss across beta values.",
            "",
            "## Limitations",
            "",
        ]
    )

    lines.extend(f"- {item}" for item in plan["limitations"])

    lines.extend(
        [
            "",
            "No GPU training was submitted.",
        ]
    )

    return "\n".join(lines) + "\n"


def main():
    """Run DPO sweep management commands."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG,
    )

    parser.add_argument(
        "--registry",
        type=Path,
        default=REGISTRY,
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    commands.add_parser("validate")
    commands.add_parser("list")

    show = commands.add_parser("show")
    show.add_argument("trial_id")

    plan = commands.add_parser("plan")

    plan.add_argument("--parent")

    plan.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    plan.add_argument(
        "--require-ready",
        action="store_true",
    )

    args = parser.parse_args()

    sweep = DPOSweep.load(args.config)

    if args.command == "validate":
        print("DPO sweep configuration validation passed.")
        print("Trials:", len(sweep.list_trials()))

    elif args.command == "list":
        for trial in sweep.list_trials():
            config = trial["configuration"]

            print(
                f"{trial['trial_id']:18} "
                f"lr={config['learning_rate']:.1e} "
                f"beta={config['beta']:.2f} "
                f"steps={config['max_steps']}"
            )

    elif args.command == "show":
        print_json(sweep.get_trial(args.trial_id))

    elif args.command == "plan":
        registry = ModelRegistry.load(args.registry)

        result = sweep.build_plan(
            registry,
            args.parent,
        )

        if args.require_ready and not result["parent_ready"]:
            raise RuntimeError("Selected SFT parent is not ready for DPO")

        args.output.mkdir(
            parents=True,
            exist_ok=True,
        )

        (args.output / "sweep_plan.json").write_text(
            json.dumps(
                result,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        markdown = render_markdown(result)

        (args.output / "sweep_plan.md").write_text(
            markdown,
            encoding="utf-8",
        )

        print(markdown)


if __name__ == "__main__":
    main()
