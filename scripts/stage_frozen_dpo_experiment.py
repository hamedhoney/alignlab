import argparse
import json
import os
import re
from pathlib import Path

from frozen_dpo_dataset import (
    build_experiment_fingerprint,
    integrate_dataset,
    integrate_preflight,
    load_frozen_selection,
    update_experiment_identity,
    validate_frozen_notebook,
)
from stage_dpo_experiment import (
    REGISTRY,
    RESOLVER,
    SOURCE,
    SWEEP,
    load_json,
    resolve_distribution,
    save_json,
    sha256_file,
    stage_notebook,
    validate_staged_notebook,
)

from alignlab.evaluation.dpo_sweep import DPOSweep
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "kaggle/dpo-frozen-run"


def stage_frozen(
    notebook,
    parent_id,
    trial_id,
    config,
    parent,
    inventory,
    frozen,
    resolver_source,
    run_id,
):
    """Stage a DPO experiment using its frozen dataset."""
    selection = frozen["selection"]

    staged, _ = stage_notebook(
        notebook=notebook,
        trial_id=trial_id,
        config=config,
        parent=parent,
        inventory=inventory,
        resolver_source=resolver_source,
        run_id=run_id,
    )

    fingerprint = build_experiment_fingerprint(
        parent,
        config,
        inventory,
        selection,
    )

    staged = integrate_dataset(staged, selection)

    staged = update_experiment_identity(
        staged,
        fingerprint,
    )

    staged = integrate_preflight(staged)

    validate_staged_notebook(staged)
    validate_frozen_notebook(staged)

    experiment = {
        "schema_version": 1,
        "experiment_type": "frozen_dpo_hyperparameter_trial",
        "run_id": run_id,
        "parent_id": parent_id,
        "trial_id": trial_id,
        "parent": parent,
        "configuration": config,
        "experiment_fingerprint": fingerprint,
        "parent_file_inventory": inventory,
        "dataset_selection": {
            "dataset_id": selection["dataset_id"],
            "dataset_revision": selection["dataset_revision"],
            "source_split": selection["source_split"],
            "selection_fingerprint": selection["selection_fingerprint"],
            "benchmark_id": selection["benchmark_id"],
            "benchmark_selection_fingerprint": selection["benchmark_selection_fingerprint"],
            "training_examples": selection["training"]["selected_count"],
            "validation_examples": selection["validation"]["selected_count"],
            "artifact_inventory": frozen["inventory"],
            "contamination_audit": frozen["audit"],
        },
        "gpu_submitted": False,
    }

    return staged, experiment


def main():
    """Stage an isolated frozen DPO experiment."""
    parser = argparse.ArgumentParser()

    parser.add_argument("--parent", required=True)
    parser.add_argument("--trial", required=True)

    args = parser.parse_args()

    registry = ModelRegistry.load(REGISTRY)
    sweep = DPOSweep.load(SWEEP)

    sweep.resolve_parent(registry, args.parent)

    config = sweep.get_trial(args.trial)

    parent, inventory = resolve_distribution(
        registry,
        args.parent,
    )

    frozen = load_frozen_selection(
        args.parent,
        parent,
        config,
    )

    run = os.environ.get("GITHUB_RUN_ID", "local")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")

    if not re.fullmatch(r"[a-zA-Z0-9-]+", run):
        raise ValueError("Invalid run identifier")

    if not attempt.isdigit():
        raise ValueError("Invalid run attempt")

    run_id = f"dpo-{args.parent}-{args.trial}-{run}-{attempt}"

    notebook, experiment = stage_frozen(
        notebook=load_json(SOURCE),
        parent_id=args.parent,
        trial_id=args.trial,
        config=config,
        parent=parent,
        inventory=inventory,
        frozen=frozen,
        resolver_source=RESOLVER.read_text(encoding="utf-8"),
        run_id=run_id,
    )

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    filename = "03_dpo_frozen_experiment.ipynb"

    notebook_path = RUN_DIR / filename

    save_json(notebook_path, notebook)

    kernel_id = f"hamedhani/alignlab-dpo-{args.parent}-{args.trial}"

    metadata = {
        "id": kernel_id,
        "title": f"AlignLab DPO {args.parent} {args.trial}",
        "code_file": filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [parent["kaggle_dataset"]],
        "competition_sources": [],
        "kernel_sources": [],
    }

    save_json(
        RUN_DIR / "kernel-metadata.json",
        metadata,
    )

    experiment.update(
        {
            "kernel_id": kernel_id,
            "git_commit": os.environ.get("GITHUB_SHA"),
            "source_notebook_sha256": sha256_file(SOURCE),
            "staged_notebook_sha256": sha256_file(notebook_path),
        }
    )

    save_json(
        RUN_DIR / "experiment.json",
        experiment,
    )

    save_json(
        RUN_DIR / "frozen_selection.json",
        frozen["selection"],
    )

    print("Frozen DPO experiment staged.")
    print("Parent:", args.parent)
    print("Trial:", args.trial)
    print(
        "Selection:",
        frozen["selection"]["selection_fingerprint"],
    )
    print(
        "Experiment fingerprint:",
        experiment["experiment_fingerprint"],
    )
    print("Contamination audit passed.")
    print("Notebook syntax validation passed.")
    print("No GPU training submitted.")

    print(
        json.dumps(
            experiment["dataset_selection"],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
