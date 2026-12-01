import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/dpo-smoke-tests"
PARENT_CONFIG = ROOT / "configs/sft-adapter.json"

REQUIRED_ARTIFACTS = (
    "smoke_result.json",
    "smoke_preflight.json",
    "training_audit.json",
    "parent_resolution.json",
)


def load_json(path: Path) -> dict:
    """Load a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict) -> None:
    """Save a structured JSON artifact."""
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    """Calculate an artifact fingerprint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_run_directory(
    directory: Path,
    run_id: str,
) -> Path:
    """Locate the authoritative output directory for a run."""
    candidates = []

    for path in sorted(directory.rglob("smoke_result.json")):
        result = load_json(path)

        if result.get("run_id") != run_id:
            print("Ignoring stale smoke result:", path)
            continue

        parent = path.parent

        missing = [
            name
            for name in REQUIRED_ARTIFACTS
            if not (parent / name).is_file()
        ]

        if missing:
            print("Ignoring incomplete output:", parent)
            print("Missing artifacts:", missing)
            continue

        candidates.append(parent)

    if not candidates:
        raise RuntimeError(
            f"No complete output directory found for {run_id}"
        )

    reference = candidates[0]

    for candidate in candidates[1:]:
        for name in REQUIRED_ARTIFACTS:
            if (
                sha256_file(reference / name)
                != sha256_file(candidate / name)
            ):
                raise RuntimeError(
                    "Conflicting authoritative run artifacts: "
                    f"{name}"
                )

    print("Authoritative run directory:", reference)

    return reference


def find_unique(
    directory: Path,
    filename: str,
) -> Path:
    """Find a unique artifact within the selected run directory."""
    path = directory / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def validate_parent(
    resolution: dict,
    config: dict,
) -> None:
    """Validate the exact resolved SFT parent."""
    if resolution.get("passed") is not True:
        raise RuntimeError("SFT parent resolution failed")

    inventory = resolution["inventory"]

    if inventory.get("passed") is not True:
        raise RuntimeError("SFT inventory verification failed")

    if inventory["file_count"] <= 0:
        raise RuntimeError("Empty SFT artifact inventory")

    for key in ("missing", "unexpected", "modified"):
        if inventory.get(key):
            raise RuntimeError(
                f"SFT inventory mismatch: {key}"
            )

    parent = resolution["parent"]

    if parent.get("passed") is not True:
        raise RuntimeError("SFT parent identity verification failed")

    for key in (
        "experiment_id",
        "method",
        "adapter_fingerprint",
        "manifest_fingerprint",
        "base_model",
    ):
        if parent.get(key) != config[key]:
            raise RuntimeError(
                f"SFT parent configuration mismatch: {key}"
            )


def validate(
    result: dict,
    audit: dict,
    preflight: dict,
    experiment: dict,
) -> None:
    """Validate completed smoke-test artifacts."""
    run_id = experiment["run_id"]
    config = experiment["configuration"]

    expected_steps = config["MAX_STEPS"]

    for artifact in (result, audit, preflight):
        if artifact.get("run_id") != run_id:
            raise RuntimeError(
                "Stale or mismatched smoke-test artifact"
            )

        if artifact.get("passed") is not True:
            raise RuntimeError(
                "Smoke-test artifact failed validation"
            )

    if result.get("experiment_type") != "dpo_smoke_test":
        raise RuntimeError("Unexpected experiment type")

    if audit.get("smoke_test") is not True:
        raise RuntimeError(
            "Expected a smoke-test training audit"
        )

    if result["global_step"] != expected_steps:
        raise RuntimeError("Incomplete smoke-test training")

    if audit["global_step"] != expected_steps:
        raise RuntimeError(
            "Training audit step count mismatch"
        )

    if result["expected_steps"] != expected_steps:
        raise RuntimeError("Expected step count mismatch")

    if preflight["expected_steps"] != expected_steps:
        raise RuntimeError("Preflight step count mismatch")

    if preflight["training_examples"] != config["MAX_TRAIN"]:
        raise RuntimeError("Training sample count mismatch")

    if preflight["validation_examples"] != config["MAX_EVAL"]:
        raise RuntimeError("Validation sample count mismatch")

    loss = float(preflight["initial_loss"])

    if not math.isfinite(loss):
        raise RuntimeError("Nonfinite initial DPO loss")

    if abs(loss - math.log(2)) > 0.05:
        raise RuntimeError("Initial DPO loss check failed")

    if not math.isclose(
        loss,
        float(result["initial_loss"]),
        abs_tol=1e-10,
        rel_tol=0,
    ):
        raise RuntimeError("Initial loss artifacts disagree")

    for name in (
        "initialization",
        "trainability",
        "optimizer",
        "reference",
        "updates",
    ):
        if audit[name].get("passed") is not True:
            raise RuntimeError(
                f"Training audit failed: {name}"
            )

    gradients = audit["gradients"]

    steps = [entry["step"] for entry in gradients]

    if steps != list(range(1, expected_steps + 1)):
        raise RuntimeError(
            "Incomplete gradient observations"
        )

    for entry in gradients:
        if entry.get("passed") is not True:
            raise RuntimeError("Gradient audit failed")

        norm = float(entry["global_gradient_norm"])

        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("Invalid gradient norm")

        if entry["nonfinite_gradient_tensors"] != 0:
            raise RuntimeError("Nonfinite gradients detected")

        if entry["nonzero_gradient_tensors"] <= 0:
            raise RuntimeError("No nonzero policy gradients")

    updates = audit["updates"]

    if updates["policy"]["changed_elements"] <= 0:
        raise RuntimeError("Policy adapter did not change")

    if updates["reference"]["changed_elements"] != 0:
        raise RuntimeError("Reference adapter changed")

    if updates.get("policy_updated") is not True:
        raise RuntimeError("Policy update check failed")

    if updates.get("reference_unchanged") is not True:
        raise RuntimeError(
            "Reference immutability check failed"
        )

    if result.get("policy_updated") is not True:
        raise RuntimeError("Smoke result policy check failed")

    if result.get("reference_unchanged") is not True:
        raise RuntimeError("Smoke result reference check failed")

    if audit.get("smoke_preflight") != preflight:
        raise RuntimeError("Embedded preflight report mismatch")

    amp = preflight.get("amp", {})
    amp_final = audit.get("amp_final", {})

    if amp.get("fp16"):
        if amp.get("scaler_available") is not True:
            raise RuntimeError("FP16 scaler unavailable")

        configured_scale = float(amp["configured_scale"])

        if not math.isfinite(configured_scale):
            raise RuntimeError("Invalid configured loss scale")

        if configured_scale <= 0:
            raise RuntimeError("Invalid configured loss scale")

        expected_scale = experiment.get(
            "amp_configuration", {}
        ).get("initial_loss_scale")

        if (
            expected_scale is not None
            and configured_scale != expected_scale
        ):
            raise RuntimeError("Configured loss scale mismatch")

        if amp_final.get("initial_scale") != configured_scale:
            raise RuntimeError("Initial loss scale mismatch")

        final_scale = float(amp_final["final_scale"])

        if not math.isfinite(final_scale) or final_scale <= 0:
            raise RuntimeError("Invalid final loss scale")

        if result.get("amp") != amp_final:
            raise RuntimeError("AMP audit artifacts disagree")


def main() -> None:
    """Collect verified DPO smoke-test diagnostics."""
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

    parser.add_argument(
        "--parent-config",
        type=Path,
        default=PARENT_CONFIG,
    )

    args = parser.parse_args()

    experiment = load_json(args.experiment)
    parent_config = load_json(args.parent_config)

    run_id = experiment["run_id"]

    if not run_id.startswith("dpo-smoke-"):
        raise RuntimeError("Invalid smoke-test run ID")

    if Path(run_id).name != run_id:
        raise RuntimeError("Unsafe smoke-test run ID")

    run_directory = find_run_directory(
        args.source,
        run_id,
    )

    artifacts = {
        name: find_unique(run_directory, name)
        for name in REQUIRED_ARTIFACTS
    }

    result = load_json(artifacts["smoke_result.json"])
    audit = load_json(artifacts["training_audit.json"])
    preflight = load_json(artifacts["smoke_preflight.json"])
    parent = load_json(artifacts["parent_resolution.json"])

    validate(
        result,
        audit,
        preflight,
        experiment,
    )

    validate_parent(parent, parent_config)

    print("Smoke-test runtime verification passed.")
    print("Exact SFT parent verification passed.")

    destination = OUTPUT / run_id

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, path in artifacts.items():
        target = destination / name

        if target.exists():
            if sha256_file(target) != sha256_file(path):
                raise RuntimeError(
                    f"Existing artifact differs: {name}"
                )
        else:
            shutil.copy2(path, target)

    experiment_target = destination / "experiment.json"

    if experiment_target.exists():
        if load_json(experiment_target) != experiment:
            raise RuntimeError("Existing experiment differs")
    else:
        shutil.copy2(
            args.experiment,
            experiment_target,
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

    inventory = {
        path.name: sha256_file(path)
        for path in sorted(destination.iterdir())
        if path.is_file()
        and path.name != "artifact_inventory.json"
    }

    save_json(
        destination / "artifact_inventory.json",
        inventory,
    )

    pointer = {
        "schema_version": 1,
        "run_id": run_id,
        "report_path": (
            destination / "diagnostics.json"
        ).relative_to(ROOT).as_posix(),
        "parent_experiment_id": parent["parent"]["experiment_id"],
        "parent_adapter_fingerprint": parent["parent"][
            "adapter_fingerprint"
        ],
        "global_step": result["global_step"],
        "passed": True,
    }

    save_json(
        OUTPUT / "latest.json",
        pointer,
    )

    print("Verified smoke test:", run_id)
    print("Completed steps:", result["global_step"])
    print("Policy updated:", result["policy_updated"])
    print("Reference unchanged:", result["reference_unchanged"])
    print("Diagnostics:", destination)
    print("Artifact collection complete.")


if __name__ == "__main__":
    main()
