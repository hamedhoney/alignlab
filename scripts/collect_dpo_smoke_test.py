import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "results/dpo-smoke-tests"


def find_unique(directory: Path, filename: str) -> Path:
    """Find a unique artifact or identical copies."""
    matches = sorted(directory.rglob(filename))

    if not matches:
        raise FileNotFoundError(filename)

    reference = matches[0].read_bytes()

    if any(path.read_bytes() != reference for path in matches[1:]):
        raise RuntimeError(f"Conflicting copies of artifact: {filename}")

    return matches[0]


def validate(
    result: dict,
    audit: dict,
    preflight: dict,
    experiment: dict,
) -> None:
    """Validate completed smoke-test artifacts."""
    run_id = experiment["run_id"]
    expected_steps = experiment["configuration"]["MAX_STEPS"]

    for artifact in (result, audit, preflight):
        if artifact.get("run_id") != run_id:
            raise RuntimeError("Stale or mismatched smoke-test artifact")

        if artifact.get("passed") is not True:
            raise RuntimeError("Smoke-test artifact failed validation")

    if audit.get("smoke_test") is not True:
        raise RuntimeError("Expected a smoke-test training audit")

    if result["global_step"] != expected_steps:
        raise RuntimeError("Incomplete smoke-test training")

    if audit["global_step"] != expected_steps:
        raise RuntimeError("Training audit step count mismatch")

    loss = float(preflight["initial_loss"])

    if not math.isfinite(loss):
        raise RuntimeError("Nonfinite initial DPO loss")

    if abs(loss - math.log(2)) > 0.05:
        raise RuntimeError("Initial DPO loss check failed")

    for name in (
        "initialization",
        "trainability",
        "optimizer",
        "reference",
        "updates",
    ):
        if audit[name].get("passed") is not True:
            raise RuntimeError(f"Training audit failed: {name}")

    gradients = audit["gradients"]

    steps = [entry["step"] for entry in gradients]

    if steps != list(range(1, expected_steps + 1)):
        raise RuntimeError("Incomplete gradient observations")

    for entry in gradients:
        if entry.get("passed") is not True:
            raise RuntimeError("Gradient audit failed")

        norm = float(entry["global_gradient_norm"])

        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("Invalid gradient norm")

    updates = audit["updates"]

    if updates["policy"]["changed_elements"] <= 0:
        raise RuntimeError("Policy adapter did not change")

    if updates["reference"]["changed_elements"] != 0:
        raise RuntimeError("Reference adapter changed")

    if updates.get("reference_unchanged") is not True:
        raise RuntimeError("Reference immutability check failed")


def main() -> None:
    """Collect and publish diagnostic artifacts locally."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--experiment",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    experiment = json.loads(args.experiment.read_text(encoding="utf-8"))

    artifacts = {
        name: find_unique(args.source, name)
        for name in (
            "smoke_result.json",
            "smoke_preflight.json",
            "training_audit.json",
        )
    }

    result = json.loads(artifacts["smoke_result.json"].read_text(encoding="utf-8"))

    audit = json.loads(artifacts["training_audit.json"].read_text(encoding="utf-8"))

    preflight = json.loads(artifacts["smoke_preflight.json"].read_text(encoding="utf-8"))

    validate(result, audit, preflight, experiment)

    destination = OUTPUT / experiment["run_id"]

    destination.mkdir(
        parents=True,
        exist_ok=False,
    )

    for name, path in artifacts.items():
        shutil.copy2(path, destination / name)

    shutil.copy2(
        args.experiment,
        destination / "experiment.json",
    )

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/generate_training_diagnostics.py"),
            "--audit",
            str(destination / "training_audit.json"),
            "--output",
            str(destination),
        ],
        check=True,
    )

    pointer = {
        "run_id": experiment["run_id"],
        "report_path": (destination / "diagnostics.json").relative_to(ROOT).as_posix(),
        "passed": True,
    }

    (OUTPUT / "latest.json").write_text(
        json.dumps(pointer, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Verified smoke test:", experiment["run_id"])
    print("Diagnostics:", destination)


if __name__ == "__main__":
    main()
