"""Stage an extended DPO profile without modifying historical sweep artifacts."""

import argparse
import os
import re
from pathlib import Path

from frozen_dpo_dataset import load_frozen_selection
from stage_dpo_experiment import REGISTRY, RESOLVER, SOURCE, SWEEP, load_json, resolve_distribution
from stage_frozen_dpo_experiment import stage_frozen
from validate_frozen_submission import NOTEBOOK_NAME, validate_parent_manifests

from alignlab.evaluation.dpo_profiles import build_plan
from alignlab.evaluation.dpo_sweep import DPOSweep
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "kaggle/dpo-profile-run"


def expected_artifacts(run_id):
    """Reconstruct the authoritative extended experiment and notebook."""
    parent_id = "sft-research"
    profile = "extended"
    if not re.fullmatch(r"dpo-sft-research-extended-[a-zA-Z0-9-]+-[0-9]+", run_id):
        raise ValueError("Invalid profile run ID")
    registry = ModelRegistry.load(REGISTRY)
    sweep = DPOSweep.load(SWEEP)
    sweep.resolve_parent(registry, parent_id)
    plan = build_plan(
        load_json(ROOT / "configs/dpo-profiles.json"),
        load_json(ROOT / "results/dpo-comparison/sft-research/comparison.json"),
        sweep,
        profile,
        parent_id,
    )
    config = plan["configuration"]
    parent, inventory = resolve_distribution(registry, parent_id)
    frozen = load_frozen_selection(parent_id, parent, config)
    if plan["requires_new_selection"] or (
        frozen["selection"]["selection_fingerprint"] != plan["required_selection_fingerprint"]
    ):
        raise ValueError("Profile requires the original frozen selection")
    validate_parent_manifests(frozen["inventory"], inventory)
    notebook, experiment = stage_frozen(
        load_json(SOURCE),
        parent_id,
        profile,
        config,
        parent,
        inventory,
        frozen,
        RESOLVER.read_text(encoding="utf-8"),
        run_id,
    )
    # Stable cell IDs permit independent reconstruction during validation.
    for index, cell in enumerate(notebook["cells"]):
        cell["id"] = f"profile-{index:04d}"
    kernel = f"hamedhani/alignlab-dpo-{parent_id}-{profile}"
    experiment.update(
        {
            "experiment_type": "frozen_dpo_profile",
            "profile": profile,
            "selected_trial": plan["selected_trial"],
            "plan_fingerprint": plan["plan_fingerprint"],
            "kernel_id": kernel,
        }
    )
    metadata = {
        "id": kernel,
        "title": "AlignLab DPO Research Extended",
        "code_file": NOTEBOOK_NAME,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [parent["kaggle_dataset"]],
        "competition_sources": [],
        "kernel_sources": [],
    }
    return {
        NOTEBOOK_NAME: notebook,
        "experiment.json": experiment,
        "kernel-metadata.json": metadata,
        "frozen_selection.json": frozen["selection"],
        "plan.json": plan,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    run = os.environ.get("GITHUB_RUN_ID", "local")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    run_id = f"dpo-sft-research-extended-{run}-{attempt}"
    from stage_dpo_experiment import save_json

    args.directory.mkdir(parents=True, exist_ok=True)
    for name, payload in expected_artifacts(run_id).items():
        save_json(args.directory / name, payload)
    print(f"Staged {run_id}; no GPU submitted.")


if __name__ == "__main__":
    main()
