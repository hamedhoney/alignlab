import hashlib
import json
import re
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
MANIFEST_NAME = "experiment_manifest.json"

TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "datasets",
    "accelerate",
    "bitsandbytes",
    "safetensors",
)

REQUIRED_ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
)


def canonical_hash(payload: Any) -> str:
    """Compute a deterministic JSON fingerprint."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def hash_file(path: Path) -> str:
    """Hash a file without loading it entirely into memory."""
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def adapter_inventory(adapter_dir: Path) -> dict[str, str]:
    """Fingerprint every adapter artifact except its own manifest."""
    adapter_dir = Path(adapter_dir)

    if not adapter_dir.is_dir():
        raise FileNotFoundError(adapter_dir)

    for filename in REQUIRED_ADAPTER_FILES:
        if not (adapter_dir / filename).is_file():
            raise FileNotFoundError(adapter_dir / filename)

    inventory = {}

    for path in sorted(adapter_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symbolic link: {path}")

        if not path.is_file():
            continue

        relative = path.relative_to(adapter_dir).as_posix()

        if relative == MANIFEST_NAME:
            continue

        inventory[relative] = hash_file(path)

    return inventory


def adapter_fingerprint(adapter_dir: Path) -> str:
    """Fingerprint adapter weights and associated artifacts."""
    return canonical_hash(adapter_inventory(adapter_dir))


def package_versions() -> dict[str, str | None]:
    """Capture installed training package versions."""
    packages = {}

    for package in TRACKED_PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None

    return packages


def validate_revision(revision: str) -> None:
    """Require an immutable Hugging Face commit revision."""
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"Expected immutable revision: {revision}")


def validate_hash(value: str) -> None:
    """Validate a SHA-256 fingerprint."""
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError(f"Invalid SHA-256 fingerprint: {value}")


def create_experiment_manifest(
    *,
    experiment_id: str,
    method: str,
    base_model_id: str,
    base_model_revision: str,
    adapter_dir: Path,
    dataset_manifests: dict[str, str],
    training_config: dict[str, Any],
    seed: int,
    parent_adapter_hash: str | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Create a content-addressed experiment manifest."""
    method = method.lower()

    if method not in {"sft", "dpo", "orpo", "grpo"}:
        raise ValueError(f"Unsupported training method: {method}")

    validate_revision(base_model_revision)

    if not experiment_id.strip():
        raise ValueError("Experiment ID cannot be empty")

    if not dataset_manifests:
        raise ValueError("Dataset manifests are required")

    for value in dataset_manifests.values():
        validate_hash(value)

    if parent_adapter_hash is not None:
        validate_hash(parent_adapter_hash)

    if method == "dpo" and parent_adapter_hash is None:
        raise ValueError("DPO requires an SFT parent fingerprint")

    if git_commit is not None:
        validate_revision(git_commit)

    inventory = adapter_inventory(adapter_dir)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "method": method,
        "created_at": datetime.now(UTC).isoformat(),
        "base_model": {
            "id": base_model_id,
            "revision": base_model_revision,
        },
        "adapter": {
            "fingerprint": canonical_hash(inventory),
            "files": inventory,
        },
        "parent_adapter_hash": parent_adapter_hash,
        "dataset_manifests": dataset_manifests,
        "training_config": training_config,
        "seed": seed,
        "git_commit": git_commit,
        "environment": package_versions(),
    }

    manifest["manifest_fingerprint"] = canonical_hash(manifest)

    return manifest


def verify_experiment_manifest(manifest: dict[str, Any]) -> bool:
    """Verify manifest schema and content fingerprint."""
    if manifest.get("schema_version") != SCHEMA_VERSION:
        return False

    payload = {key: value for key, value in manifest.items() if key != "manifest_fingerprint"}

    return canonical_hash(payload) == manifest.get("manifest_fingerprint")


def save_experiment_manifest(
    manifest: dict[str, Any],
    adapter_dir: Path,
) -> Path:
    """Save a validated manifest beside the adapter weights."""
    if not verify_experiment_manifest(manifest):
        raise ValueError("Invalid experiment manifest")

    path = Path(adapter_dir) / MANIFEST_NAME

    path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return path


def load_experiment_manifest(adapter_dir: Path) -> dict[str, Any]:
    """Load and validate an adapter experiment manifest."""
    path = Path(adapter_dir) / MANIFEST_NAME

    manifest = json.loads(path.read_text(encoding="utf-8"))

    if not verify_experiment_manifest(manifest):
        raise ValueError(f"Invalid experiment manifest: {path}")

    return manifest


def verify_adapter(adapter_dir: Path) -> dict[str, Any]:
    """Compare current adapter files against the recorded inventory."""
    manifest = load_experiment_manifest(adapter_dir)

    expected = manifest["adapter"]["files"]
    actual = adapter_inventory(adapter_dir)

    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))

    modified = sorted(
        name for name in set(expected).intersection(actual) if expected[name] != actual[name]
    )

    actual_hash = canonical_hash(actual)
    expected_hash = manifest["adapter"]["fingerprint"]

    return {
        "experiment_id": manifest["experiment_id"],
        "expected_fingerprint": expected_hash,
        "actual_fingerprint": actual_hash,
        "missing_files": missing,
        "unexpected_files": unexpected,
        "modified_files": modified,
        "passed": (
            not missing and not unexpected and not modified and actual_hash == expected_hash
        ),
    }


def verify_lineage(
    parent_dir: Path,
    child_dir: Path,
) -> dict[str, Any]:
    """Verify adapter integrity and recorded parent-child lineage."""
    parent = load_experiment_manifest(parent_dir)
    child = load_experiment_manifest(child_dir)

    parent_integrity = verify_adapter(parent_dir)
    child_integrity = verify_adapter(child_dir)

    parent_hash = parent["adapter"]["fingerprint"]
    expected_parent = child["parent_adapter_hash"]

    parent_matches = parent_hash == expected_parent
    base_matches = parent["base_model"] == child["base_model"]

    method_matches = child["method"] != "dpo" or parent["method"] == "sft"

    return {
        "parent_experiment": parent["experiment_id"],
        "child_experiment": child["experiment_id"],
        "parent_integrity": parent_integrity["passed"],
        "child_integrity": child_integrity["passed"],
        "parent_fingerprint_matches": parent_matches,
        "base_model_matches": base_matches,
        "training_method_matches": method_matches,
        "passed": all(
            (
                parent_integrity["passed"],
                child_integrity["passed"],
                parent_matches,
                base_matches,
                method_matches,
            )
        ),
    }
