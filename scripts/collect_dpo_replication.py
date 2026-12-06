"""Collect a verified seed replication without altering the sweep."""

import argparse
import shutil
import tempfile
from pathlib import Path

from collect_frozen_dpo_results import (
    build_inventory,
    find_unique,
    load_json,
    require_equal,
    require_passed,
    save_json,
    sha256_file,
    verify_existing,
)
from stage_dpo_replication import validate

from alignlab.evaluation.dpo_diagnostics import analyze_dpo, render_markdown


def collect(original, source, seed, run, attempt, results):
    receipt = load_json(original / "submission_receipt.json")
    require_passed(receipt, "receipt")
    require_equal(receipt["experiment_type"], "dpo_replication_submission", "type")
    require_equal(receipt["github_run_id"], run, "submission run")
    require_equal(receipt["github_run_attempt"], attempt, "submission attempt")
    require_equal(receipt["seed"], seed, "seed")
    for key in ("gpu_authorized", "gpu_submitted"):
        if receipt.get(key) is not True:
            raise ValueError(f"Missing authorization: {key}")
    run_id = (
        f"dpo-sft-research-seed-{seed}-{receipt['staging_run_id']}-{receipt['staging_attempt']}"
    )
    verified = validate(original, seed, run_id)
    require_equal(load_json(original / "submission_validation.json"), verified, "validation")
    for key, value in verified.items():
        if key != "gpu_submitted":
            require_equal(receipt[key], value, key)
    exp = load_json(original / "experiment.json")
    require_equal(receipt["configuration"], exp["configuration"], "configuration")
    require_equal(exp["configuration"]["max_steps"], 200, "steps")
    runtime = find_unique(source, "dpo_experiment_report.json", run_id)
    report = load_json(runtime)
    diagnostics = analyze_dpo(exp, report)
    destination = results / "sft-research" / f"seed-{seed}" / run_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary)
        for name in ("experiment.json", "submission_validation.json", "submission_receipt.json"):
            shutil.copy2(original / name, staged / name)
        shutil.copy2(runtime, staged / runtime.name)
        diagnostics["source_artifacts"] = {
            path.name: sha256_file(path) for path in staged.iterdir()
        }
        save_json(staged / "diagnostics.json", diagnostics)
        (staged / "diagnostics.md").write_text(render_markdown(diagnostics), encoding="utf-8")
        save_json(
            staged / "collection_report.json",
            {
                **receipt,
                "experiment_type": "dpo_replication_collection",
                "training_completed": True,
                "runtime_verified": True,
                "optimizer_steps": report["global_step"],
                **{k: diagnostics["validation"][k] for k in ("reward_accuracy", "reward_margin")},
                "runtime_seconds": diagnostics["efficiency"]["runtime_seconds"],
            },
        )
        save_json(staged / "artifact_inventory.json", build_inventory(staged))
        if destination.exists():
            verify_existing(destination, staged)
        else:
            shutil.copytree(staged, destination)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "source", "results"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(123, 456), required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--attempt", default="1")
    collect(**vars(parser.parse_args()))
