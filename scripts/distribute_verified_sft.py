import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi
from publish_verified_adapter import (
    download_adapter,
    find_adapter,
    validate_adapter,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/sft-adapter.json"
OUTPUT = ROOT / "artifacts/sft-distribution"

DATASET_METADATA = "dataset-metadata.json"


def save_json(path: Path, payload: dict) -> None:
    """Write a structured JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_config(path: Path) -> dict:
    """Load and validate the pinned SFT configuration."""
    config = json.loads(path.read_text(encoding="utf-8"))

    if config.get("schema_version") != 1:
        raise ValueError("Unsupported configuration schema")

    if config.get("method") != "sft":
        raise ValueError("Expected an SFT adapter")

    if not re.fullmatch(r"[a-f0-9]{40}", config["revision"]):
        raise ValueError("Hugging Face revision must be immutable")

    for key in ("adapter_fingerprint", "manifest_fingerprint"):
        if not re.fullmatch(r"[a-f0-9]{64}", config[key]):
            raise ValueError(f"Invalid fingerprint: {key}")

    for key in ("repository", "kaggle_dataset"):
        if not re.fullmatch(
            r"[\w.-]+/[\w.-]+",
            config[key],
        ):
            raise ValueError(f"Invalid repository identifier: {key}")

    return config


def verify_expected(report: dict, config: dict) -> None:
    """Require the exact configured SFT artifact."""
    if report.get("passed") is not True:
        raise RuntimeError("Adapter verification failed")

    for key in (
        "experiment_id",
        "adapter_fingerprint",
        "manifest_fingerprint",
        "base_model",
    ):
        if report[key] != config[key]:
            raise RuntimeError(f"Configured artifact mismatch: {key}")

    if config["method"] == "dpo":
        if report.get("method") != "dpo" or report["datasets"] != config["datasets"]:
            raise RuntimeError("DPO method or dataset identity mismatch")

    datasets = report["datasets"]

    if datasets["training"]["num_examples"] != config["training_examples"]:
        raise RuntimeError("Training example count mismatch")

    if datasets["validation"]["num_examples"] != config["validation_examples"]:
        raise RuntimeError("Validation example count mismatch")


def file_inventory(directory: Path) -> dict[str, str]:
    """Hash every adapter artifact using SHA-256."""
    inventory = {}

    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"Unexpected symbolic link: {path}")

        if not path.is_file():
            continue

        relative = path.relative_to(directory).as_posix()

        if relative == DATASET_METADATA:
            continue

        digest = hashlib.sha256()

        with path.open("rb") as stream:
            for chunk in iter(
                lambda: stream.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        inventory[relative] = digest.hexdigest()

    if not inventory:
        raise RuntimeError("Adapter inventory is empty")

    return inventory


def run_kaggle(*arguments: str) -> str:
    """Execute the authenticated Kaggle CLI."""
    result = subprocess.run(
        ["kaggle", *arguments],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.stdout:
        print(result.stdout)

    if result.returncode != 0:
        raise RuntimeError(f"Kaggle command failed: {result.stderr.strip()}")

    return result.stdout


def download_source(
    config: dict,
    destination: Path,
    token: str,
) -> tuple[Path, dict]:
    """Download and verify the immutable Hugging Face artifact."""
    api = HfApi(token=token)

    info = api.model_info(
        config["repository"],
        revision=config["revision"],
    )

    if info.sha != config["revision"]:
        raise RuntimeError("Hugging Face revision mismatch")

    path = download_adapter(
        config["repository"],
        config["revision"],
        destination,
        token,
    )

    report = validate_adapter(path, config["method"])

    verify_expected(report, config)

    return path, report


def prepare_dataset(
    adapter: Path,
    destination: Path,
    config: dict,
) -> dict:
    """Prepare the complete verified adapter for Kaggle."""
    shutil.copytree(adapter, destination)

    metadata_path = destination / DATASET_METADATA

    if metadata_path.exists():
        raise RuntimeError("Unexpected dataset metadata in adapter")

    metadata = {
        "title": "AlignLab QLoRA Adapter",
        "id": config["kaggle_dataset"],
        "licenses": [{"name": "other"}],
    }

    save_json(metadata_path, metadata)

    return file_inventory(destination)


def publish_dataset(
    directory: Path,
    config: dict,
) -> str:
    """Create a new version of the existing Kaggle dataset."""
    experiment = config["experiment_id"]
    revision = config["revision"][:12]

    method = config["method"].upper()
    message = f"Verified {method} adapter {experiment}; Hugging Face revision {revision}"

    return run_kaggle(
        "datasets",
        "version",
        "-p",
        str(directory),
        "-m",
        message,
        "--dir-mode",
        "zip",
    )


def download_published_dataset(
    config: dict,
    destination: Path,
    expected_inventory: dict,
    attempts: int = 30,
    interval: int = 20,
) -> tuple[Path, dict]:
    """Wait for the published Kaggle artifact and verify its contents."""
    last_error = None

    for attempt in range(1, attempts + 1):
        print(f"Verification attempt {attempt}/{attempts}")

        if destination.exists():
            shutil.rmtree(destination)

        destination.mkdir(parents=True)

        try:
            run_kaggle(
                "datasets",
                "download",
                "-d",
                config["kaggle_dataset"],
                "-p",
                str(destination),
                "--unzip",
                "--force",
            )

            # Kaggle may archive nested manifest directories.
            manifest_archive = destination / "manifests.zip"

            if manifest_archive.is_file():
                import zipfile

                with zipfile.ZipFile(manifest_archive) as archive:
                    for member in archive.infolist():
                        target = (destination / member.filename).resolve()

                        if not target.is_relative_to(destination.resolve()):
                            raise RuntimeError("Unsafe manifest archive path")

                    names = archive.namelist()

                    if all(name.startswith("manifests/") for name in names):
                        archive.extractall(destination)
                    else:
                        archive.extractall(destination / "manifests")

                manifest_archive.unlink()

            adapter = find_adapter(destination)

            metadata = adapter / DATASET_METADATA

            if metadata.is_file():
                metadata.unlink()

            actual_inventory = file_inventory(adapter)

            if actual_inventory != expected_inventory:
                raise RuntimeError("Published dataset inventory differs from source")

            report = validate_adapter(adapter, config["method"])

            verify_expected(report, config)

            return adapter, report

        except (
            RuntimeError,
            ValueError,
            FileNotFoundError,
            KeyError,
        ) as error:
            last_error = error
            print("Waiting for verified dataset:", error)

            if attempt < attempts:
                time.sleep(interval)

    raise RuntimeError(f"Kaggle verification did not complete: {last_error}")


def distribute(
    config: dict,
    token: str,
    dry_run: bool,
) -> dict:
    """Execute the verified adapter distribution pipeline."""
    with tempfile.TemporaryDirectory() as temporary:
        workspace = Path(temporary)

        source, source_report = download_source(
            config,
            workspace / "huggingface",
            token,
        )

        print("Hugging Face source verified.")

        inventory = prepare_dataset(
            source,
            workspace / "dataset",
            config,
        )

        report = {
            "schema_version": 1,
            "experiment_type": "verified_sft_distribution",
            "source_repository": config["repository"],
            "source_revision": config["revision"],
            "destination_dataset": config["kaggle_dataset"],
            "source_verification": source_report,
            "file_inventory": inventory,
            "file_count": len(inventory),
            "dry_run": dry_run,
            "published": False,
            "passed": False,
        }

        if dry_run:
            report["passed"] = True
            report["status"] = "dry_run_verified"
            return report

        publication_output = publish_dataset(
            workspace / "dataset",
            config,
        )

        _, destination_report = download_published_dataset(
            config,
            workspace / "downloaded",
            inventory,
        )

        if destination_report != source_report:
            raise RuntimeError("Destination verification differs from source")

        report.update(
            {
                "publication_output": publication_output,
                "destination_verification": destination_report,
                "published": True,
                "status": "verified_distribution",
                "passed": True,
            }
        )

        return report


def main() -> int:
    """Distribute the configured SFT adapter."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT / "distribution_report.json",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    try:
        config = load_config(args.config)

        token = os.environ.get("HF_TOKEN")

        if not token:
            raise RuntimeError("Missing HF_TOKEN")

        if not args.dry_run and not os.environ.get("KAGGLE_API_TOKEN"):
            raise RuntimeError("Missing KAGGLE_API_TOKEN")

        report = distribute(
            config,
            token,
            args.dry_run,
        )

    except Exception as error:
        report = {
            "schema_version": 1,
            "status": "failed",
            "passed": False,
            "error": str(error),
        }

    save_json(args.output, report)

    print(json.dumps(report, indent=2))

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
