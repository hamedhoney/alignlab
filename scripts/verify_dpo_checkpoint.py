"""Inventory a trusted Trainer checkpoint before external archival or recovery."""

import argparse
import hashlib
import json
from pathlib import Path


def inventory_checkpoint(directory, experiment):
    """Check structural completeness and bind files to an experiment identity."""
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Invalid checkpoint directory")
    state = json.loads((directory / "trainer_state.json").read_text())
    step = state["global_step"]
    maximum = experiment["configuration"]["max_steps"]
    if type(step) is not int or not 0 < step <= maximum:
        raise ValueError("Invalid checkpoint step")
    if directory.name != f"checkpoint-{step}":
        raise ValueError("Checkpoint directory does not match trainer state")
    required = {"optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth"}
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symbolic links are not allowed")
        if path.is_file():
            if not path.stat().st_size:
                raise ValueError(f"Empty checkpoint file: {path.name}")
            with path.open("rb") as stream:
                files[path.relative_to(directory).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    if not required.issubset(files):
        raise ValueError(f"Missing checkpoint state: {sorted(required - files.keys())}")
    if "scaler.pt" not in files:
        raise ValueError("Missing FP16 scaler state")
    if not any(
        name.endswith("adapter_model.safetensors")
        and str(Path(name).with_name("adapter_config.json")) in files
        for name in files
    ):
        raise ValueError("Missing adapter weights or configuration")
    return {
        "schema_version": 1,
        "run_id": experiment["run_id"],
        "experiment_fingerprint": experiment["experiment_fingerprint"],
        "plan_fingerprint": experiment["plan_fingerprint"],
        "global_step": step,
        "files": files,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.manifest.resolve().is_relative_to(args.checkpoint.resolve()):
        raise ValueError("Manifest must be outside checkpoint directory")
    experiment = json.loads(args.experiment.read_text())
    report = inventory_checkpoint(args.checkpoint, experiment)
    if args.verify:
        if json.loads(args.manifest.read_text()) != report:
            raise ValueError("Checkpoint inventory mismatch")
    else:
        with args.manifest.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
    print("Checkpoint structural inventory passed; resume not tested.")


if __name__ == "__main__":
    main()
