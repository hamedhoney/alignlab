"""Collect the extended profile without modifying the historical sweep."""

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

from alignlab.evaluation.dpo_diagnostics import analyze_dpo, render_markdown

CANONICAL_KERNEL = "hamedhani/alignlab-dpo-research-extended"
LEGACY_KERNEL = "hamedhani/alignlab-dpo-sft-research-extended"
LEGACY_RUN = "dpo-sft-research-extended-47557730364-1"


def resolve_kernel(run_id, recorded):
    """Resolve only the known historical slug mismatch."""
    if recorded == CANONICAL_KERNEL:
        return CANONICAL_KERNEL
    if run_id == LEGACY_RUN and recorded == LEGACY_KERNEL:
        return CANONICAL_KERNEL
    raise ValueError("Unexpected recorded kernel identity")


def collect(original, submission, source, run, attempt, results):
    """Verify submission and runtime identities before publishing diagnostics."""
    if not all(x.isascii() and x.isdecimal() and int(x) > 0 for x in (run, attempt)):
        raise ValueError("Invalid run identifiers")
    run_id = f"dpo-sft-research-extended-{run}-{attempt}"
    paths = {
        name: find_unique(original, name, run_id if name != "plan.json" else None)
        for name in ("experiment.json", "plan.json", "submission_validation.json")
    }
    paths["submission_receipt.json"] = find_unique(submission, "submission_receipt.json", run_id)
    paths["dpo_experiment_report.json"] = find_unique(source, "dpo_experiment_report.json", run_id)
    exp, plan, val, receipt, report = (load_json(p) for p in paths.values())
    require_equal(exp["experiment_type"], "frozen_dpo_profile", "experiment type")
    require_equal(val["experiment_type"], "dpo_profile_submission_validation", "validation type")
    require_equal(receipt["experiment_type"], "dpo_profile_submission", "receipt type")
    for payload in (val, receipt):
        require_passed(payload, "submission")
        for key in ("run_id", "kernel_id", "plan_fingerprint", "experiment_fingerprint"):
            require_equal(payload[key], exp[key], key)
        require_equal(
            payload["selection_fingerprint"], plan["required_selection_fingerprint"], "selection"
        )
    require_equal(receipt["gpu_authorized"], True, "authorization")
    require_equal(receipt["gpu_submitted"], True, "submission")
    require_equal(receipt["github_run_id"], run, "run")
    require_equal(receipt["github_run_attempt"], attempt, "attempt")
    require_equal(exp["run_id"], run_id, "experiment run")
    require_equal(exp["parent_id"], "sft-research", "parent")
    require_equal(exp["profile"], "extended", "profile")
    require_equal(exp["trial_id"], "extended", "trial")
    retrieval_kernel = resolve_kernel(run_id, exp["kernel_id"])
    require_equal(exp["plan_fingerprint"], plan["plan_fingerprint"], "plan")
    require_equal(exp["configuration"], plan["configuration"], "configuration")
    require_equal(receipt["configuration"], exp["configuration"], "receipt configuration")
    require_equal(exp["configuration"]["max_steps"], 500, "steps")
    require_equal(
        exp["dataset_selection"]["selection_fingerprint"], val["selection_fingerprint"], "dataset"
    )
    notebook = paths["experiment.json"].parent / "03_dpo_frozen_experiment.ipynb"
    require_equal(sha256_file(notebook), val["notebook_sha256"], "notebook")
    require_equal(receipt["notebook_sha256"], val["notebook_sha256"], "receipt notebook")
    # The runtime report retains the original frozen-trial schema. Adapt only
    # the type discriminator for the shared diagnostics engine.
    diagnostics = analyze_dpo({**exp, "experiment_type": "frozen_dpo_hyperparameter_trial"}, report)
    diagnostics["profile"] = "extended"
    diagnostics["source_artifacts"] = {name: sha256_file(path) for name, path in paths.items()}
    destination = Path(results) / "sft-research" / "extended" / run_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary)
        for name, path in paths.items():
            shutil.copy2(path, staged / name)
        save_json(staged / "diagnostics.json", diagnostics)
        (staged / "diagnostics.md").write_text(render_markdown(diagnostics), encoding="utf-8")
        save_json(
            staged / "collection_report.json",
            {
                "schema_version": 1,
                "experiment_type": "dpo_profile_collection",
                "run_id": run_id,
                "parent_id": "sft-research",
                "profile": "extended",
                "recorded_kernel_id": exp["kernel_id"],
                "retrieval_kernel_id": retrieval_kernel,
                "experiment_fingerprint": exp["experiment_fingerprint"],
                "selection_fingerprint": val["selection_fingerprint"],
                "optimizer_steps": report["global_step"],
                "gpu_submitted": True,
                "training_completed": True,
                "runtime_verified": True,
                "passed": True,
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
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "submission", "source", "results"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--attempt", default="1")
    collect(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
