"""Independently reconstruct and validate staged profile artifacts on CPU."""

import argparse
from pathlib import Path

from stage_dpo_experiment import load_json, save_json, sha256_file
from stage_dpo_profile import RUN_DIR, expected_artifacts
from validate_frozen_submission import NOTEBOOK_NAME


def validate(directory):
    experiment = load_json(directory / "experiment.json")
    expected = expected_artifacts(experiment["run_id"])
    for name, payload in expected.items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or load_json(path) != payload:
            raise ValueError(f"Profile artifact mismatch: {name}")
    return {
        "schema_version": 1,
        "experiment_type": "dpo_profile_submission_validation",
        "run_id": experiment["run_id"],
        "kernel_id": experiment["kernel_id"],
        "plan_fingerprint": experiment["plan_fingerprint"],
        "experiment_fingerprint": experiment["experiment_fingerprint"],
        "selection_fingerprint": experiment["dataset_selection"]["selection_fingerprint"],
        "notebook_sha256": sha256_file(directory / NOTEBOOK_NAME),
        "passed": True,
        "gpu_authorized": False,
        "gpu_submitted": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    report = validate(args.directory)
    save_json(args.directory / "submission_validation.json", report)
    print(report)


if __name__ == "__main__":
    main()
