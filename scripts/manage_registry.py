import argparse
import json
from pathlib import Path

from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/model-registry.json"


def print_json(payload):
    """Print a JSON object."""
    print(json.dumps(payload, indent=2, allow_nan=False))


def main():
    """Run registry management commands."""
    parser = argparse.ArgumentParser()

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
    commands.add_parser("summary")

    show = commands.add_parser("show")
    show.add_argument("model_id")

    lineage = commands.add_parser("lineage")
    lineage.add_argument("model_id")

    export = commands.add_parser("export-sft")
    export.add_argument("model_id")
    export.add_argument("--output", type=Path, required=True)

    register = commands.add_parser("register-publication")
    register.add_argument("model_id")
    register.add_argument("--report", type=Path, required=True)
    register.add_argument("--kaggle-dataset", required=True)

    args = parser.parse_args()

    registry = ModelRegistry.load(args.registry)

    if args.command == "validate":
        print("Model registry validation passed.")
        print_json(registry.summary())

    elif args.command == "list":
        for model_id, model in sorted(registry.models.items()):
            print(f"{model_id:20} {model['method']:8} {model['status']}")

    elif args.command == "summary":
        print_json(registry.summary())

    elif args.command == "show":
        print_json(registry.get(args.model_id))

    elif args.command == "lineage":
        print(" -> ".join(registry.lineage(args.model_id)))

    elif args.command == "export-sft":
        config = registry.export_sft_config(args.model_id)

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            json.dumps(config, indent=2) + "\n",
            encoding="utf-8",
        )

        print("Exported:", args.output)

    elif args.command == "register-publication":
        report = json.loads(args.report.read_text(encoding="utf-8"))

        registry.register_publication(
            args.model_id,
            report,
            args.kaggle_dataset,
        )

        registry.save(args.registry)

        print("Registered:", args.model_id)
        print_json(registry.get(args.model_id))


if __name__ == "__main__":
    main()
