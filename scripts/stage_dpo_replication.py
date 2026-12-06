"""Stage and independently verify seed replications without GPU submission."""

import argparse
import os
from pathlib import Path

from frozen_dpo_dataset import load_frozen_selection
from stage_dpo_experiment import (
    REGISTRY,
    RESOLVER,
    SOURCE,
    SWEEP,
    load_json,
    resolve_distribution,
    save_json,
    sha256_file,
)
from stage_frozen_dpo_experiment import stage_frozen
from validate_frozen_submission import NOTEBOOK_NAME, validate_parent_manifests

from alignlab.evaluation.dpo_sweep import DPOSweep
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
PARENT = "sft-research"
SELECTION = "929eae28d38cc070f9ce48e04377915624c6241e8e4bb75473ca303b957d69e6"


def expected(seed, run_id):
    """Keep dataset sampling seed independent of trainer seed."""
    if seed not in (123, 456):
        raise ValueError("Unsupported replication seed")
    registry = ModelRegistry.load(REGISTRY)
    sweep = DPOSweep.load(SWEEP)
    sweep.resolve_parent(registry, PARENT)
    comparison = load_json(ROOT / "results/dpo-comparison/sft-research/comparison.json")
    if comparison["selected_trial"] != "baseline" or not comparison["sweep_complete"]:
        raise ValueError("Baseline selection not verified")
    baseline = sweep.get_trial("baseline")
    parent, inventory = resolve_distribution(registry, PARENT)
    frozen = load_frozen_selection(PARENT, parent, baseline)
    if frozen["selection"]["selection_fingerprint"] != SELECTION:
        raise ValueError("Unexpected frozen selection")
    validate_parent_manifests(frozen["inventory"], inventory)
    config = {**baseline, "seed": seed}
    trial = f"seed-{seed}"
    notebook, experiment = stage_frozen(
        load_json(SOURCE),
        PARENT,
        trial,
        config,
        parent,
        inventory,
        frozen,
        RESOLVER.read_text(encoding="utf-8"),
        run_id,
    )
    for index, cell in enumerate(notebook["cells"]):
        cell["id"] = f"replication-{index:04d}"
    kernel = f"hamedhani/alignlab-dpo-sft-research-seed-{seed}"
    experiment.update(kernel_id=kernel, replication_seed=seed, selected_trial="baseline")
    metadata = {
        "id": kernel,
        "title": f"AlignLab DPO SFT Research Seed {seed}",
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
    }


def validate(directory, seed, run_id):
    for name, payload in expected(seed, run_id).items():
        path = directory / name
        if path.is_symlink() or load_json(path) != payload:
            raise ValueError(f"Replication artifact mismatch: {name}")
    experiment = load_json(directory / "experiment.json")
    return {
        "run_id": run_id,
        "seed": seed,
        "kernel_id": experiment["kernel_id"],
        "experiment_fingerprint": experiment["experiment_fingerprint"],
        "selection_fingerprint": SELECTION,
        "notebook_sha256": sha256_file(directory / NOTEBOOK_NAME),
        "passed": True,
        "gpu_submitted": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(123, 456), required=True)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    run = os.environ.get("GITHUB_RUN_ID", "local")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    run_id = f"dpo-{PARENT}-seed-{args.seed}-{run}-{attempt}"
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, payload in expected(args.seed, run_id).items():
        save_json(args.directory / name, payload)
    report = validate(args.directory, args.seed, run_id)
    save_json(args.directory / "submission_validation.json", report)
    print(report)


if __name__ == "__main__":
    main()
