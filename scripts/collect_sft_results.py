import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from alignlab.evaluation.sft_diagnostics import (
    analyze_sft,
    render_markdown,
    render_svg,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/sft-training"

REQUIRED = (
    "sft_preflight.json",
    "sft_training_report.json",
)


def load_json(path):
    """Load a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, payload):
    """Save a JSON artifact."""
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path):
    """Calculate a SHA-256 file fingerprint."""
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def find_run_directory(source, run_id):
    """Find authoritative artifacts for the requested experiment."""
    candidates = []

    for path in sorted(source.rglob("sft_training_report.json")):
        report = load_json(path)

        if report.get("run_id") != run_id:
            continue

        directory = path.parent

        if all((directory / name).is_file() for name in REQUIRED):
            candidates.append(directory)

    if not candidates:
        raise RuntimeError(f"No completed SFT experiment found: {run_id}")

    reference = candidates[0]

    for candidate in candidates[1:]:
        for name in REQUIRED:
            if sha256_file(candidate / name) != sha256_file(reference / name):
                raise RuntimeError(f"Conflicting experiment artifact: {name}")

    return reference


def validate_identity(experiment):
    """Reject unsafe or inconsistent experiment identifiers."""
    profile = experiment["profile"]
    run_id = experiment["run_id"]

    if profile not in {"smoke", "pilot", "research", "full"}:
        raise ValueError("Invalid SFT profile")

    pattern = rf"sft-{profile}-[0-9]+-[0-9]+"

    if not re.fullmatch(pattern, run_id):
        raise ValueError("Invalid experiment run ID")

    expected_kernel = f"hamedhani/alignlab-sft-{profile}"

    if experiment["kernel_id"] != expected_kernel:
        raise ValueError("Unexpected Kaggle kernel")


def build_inventory(directory):
    """Fingerprint all collected experiment files."""
    return {
        path.name: sha256_file(path)
        for path in sorted(directory.iterdir())
        if path.is_file() and path.name != "artifact_inventory.json"
    }


def collect(source, experiment_path, results=RESULTS):
    """Collect and validate a completed SFT experiment."""
    experiment = load_json(experiment_path)

    validate_identity(experiment)

    run_id = experiment["run_id"]
    profile = experiment["profile"]

    directory = find_run_directory(source, run_id)

    preflight = load_json(directory / "sft_preflight.json")
    report = load_json(directory / "sft_training_report.json")

    diagnostics = analyze_sft(
        report,
        preflight,
        experiment,
    )

    profile_dir = results / profile

    profile_dir.mkdir(parents=True, exist_ok=True)

    destination = profile_dir / run_id

    with tempfile.TemporaryDirectory(
        prefix=".sft-results-",
        dir=profile_dir,
    ) as temporary:
        staged = Path(temporary) / "experiment"

        staged.mkdir()

        for name in REQUIRED:
            shutil.copy2(directory / name, staged / name)

        shutil.copy2(
            experiment_path,
            staged / "experiment.json",
        )

        save_json(
            staged / "diagnostics.json",
            diagnostics,
        )

        (staged / "diagnostics.md").write_text(
            render_markdown(diagnostics),
            encoding="utf-8",
        )

        (staged / "learning_curves.svg").write_text(
            render_svg(diagnostics),
            encoding="utf-8",
        )

        inventory = build_inventory(staged)

        save_json(
            staged / "artifact_inventory.json",
            inventory,
        )

        if destination.exists():
            recorded = load_json(destination / "artifact_inventory.json")

            if build_inventory(destination) != recorded:
                raise RuntimeError("Existing artifact integrity failed")

            if recorded != inventory:
                raise RuntimeError("Existing experiment differs")

            print("Experiment already collected:", run_id)

        else:
            staged.rename(destination)

    pointer = {
        "schema_version": 1,
        "profile": profile,
        "run_id": run_id,
        "report_path": (destination / "diagnostics.json").relative_to(results).as_posix(),
        "passed": True,
    }

    temporary_pointer = profile_dir / ".latest.json.tmp"

    save_json(temporary_pointer, pointer)

    temporary_pointer.replace(profile_dir / "latest.json")

    print(render_markdown(diagnostics))
    print("Collected:", destination)

    return destination


def main():
    """Run SFT experiment collection."""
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
        "--results",
        type=Path,
        default=RESULTS,
    )

    args = parser.parse_args()

    collect(
        args.source,
        args.experiment,
        args.results,
    )


if __name__ == "__main__":
    main()
