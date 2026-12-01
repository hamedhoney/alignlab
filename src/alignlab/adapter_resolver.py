import hashlib
import json
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path

REQUIRED_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "experiment_manifest.json",
    "manifests/training.json",
    "manifests/validation.json",
    "manifests/validation_audit.json",
}

IGNORED_FILES = {
    "dataset-metadata.json",
    ".gitattributes",
}

REQUIRED_MANIFESTS = {
    "training.json",
    "validation.json",
    "validation_audit.json",
}

MAX_MANIFEST_BYTES = 64 * 1024 * 1024


def sha256_file(path: Path) -> str:
    """Calculate the SHA-256 fingerprint of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def adapter_file_inventory(
    directory: Path,
) -> dict[str, str]:
    """Calculate fingerprints for all adapter artifacts."""
    if not directory.is_dir():
        raise FileNotFoundError(directory)

    inventory = {}

    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"Unexpected symbolic link: {path}")

        if not path.is_file():
            continue

        relative = path.relative_to(directory).as_posix()

        if relative in IGNORED_FILES:
            continue

        inventory[relative] = sha256_file(path)

    return inventory


def validate_expected_inventory(
    expected: dict[str, str],
) -> None:
    """Validate the configured distribution inventory."""
    if not REQUIRED_FILES.issubset(expected):
        missing = sorted(REQUIRED_FILES - set(expected))

        raise RuntimeError(f"Expected inventory lacks required files: {missing}")

    for name, digest in expected.items():
        path = Path(name)

        if path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts:
            raise RuntimeError(f"Invalid inventory path: {name}")

        if not isinstance(digest, str):
            raise RuntimeError(f"Invalid fingerprint type: {name}")

        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise RuntimeError(f"Invalid SHA-256 fingerprint: {name}")


def extract_manifest_archive(
    archive_path: Path,
    destination: Path,
) -> None:
    """Safely extract a packaged manifest directory."""
    manifest_dir = destination / "manifests"

    manifest_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()

        total_size = sum(member.file_size for member in members)

        if total_size > MAX_MANIFEST_BYTES:
            raise RuntimeError("Manifest archive is too large")

        extracted = set()

        for member in members:
            name = member.filename

            if "\\" in name:
                raise RuntimeError("Invalid archive path")

            relative = Path(name)

            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError("Unsafe manifest archive path")

            mode = member.external_attr >> 16

            if stat.S_ISLNK(mode):
                raise RuntimeError("Archive contains a symbolic link")

            if member.is_dir():
                continue

            if not relative.parts:
                raise RuntimeError("Empty manifest archive path")

            if relative.parts[0] == "manifests":
                relative = Path(*relative.parts[1:])

            if not relative.parts:
                raise RuntimeError("Empty manifest archive path")

            target = manifest_dir / relative

            if not target.resolve().is_relative_to(manifest_dir.resolve()):
                raise RuntimeError("Unsafe manifest destination")

            if target in extracted:
                raise RuntimeError("Duplicate manifest archive entry")

            extracted.add(target)

            target.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            if target.exists():
                if target.read_bytes() != archive.read(member):
                    raise RuntimeError(f"Conflicting manifest file: {relative}")

                continue

            with archive.open(member) as source:
                with target.open("xb") as output:
                    shutil.copyfileobj(source, output)


def verify_manifest_directory(
    directory: Path,
) -> None:
    """Require all training and validation manifests."""
    manifest_dir = directory / "manifests"

    if not manifest_dir.is_dir():
        raise RuntimeError("Manifest directory is missing")

    missing = sorted(name for name in REQUIRED_MANIFESTS if not (manifest_dir / name).is_file())

    if missing:
        raise RuntimeError(f"Required manifests missing: {missing}")


def verify_file_inventory(
    directory: Path,
    expected: dict[str, str],
) -> dict:
    """Require an exact match with the verified distribution."""
    validate_expected_inventory(expected)

    actual = adapter_file_inventory(directory)

    missing = sorted(set(expected) - set(actual))

    unexpected = sorted(set(actual) - set(expected))

    modified = sorted(
        name for name in set(expected).intersection(actual) if expected[name] != actual[name]
    )

    if missing or unexpected or modified:
        raise RuntimeError(
            "Adapter inventory mismatch: "
            f"missing={missing}, "
            f"unexpected={unexpected}, "
            f"modified={modified}"
        )

    return {
        "file_count": len(actual),
        "missing": missing,
        "unexpected": unexpected,
        "modified": modified,
        "passed": True,
    }


def verify_parent_manifest(
    directory: Path,
    expected: dict,
) -> dict:
    """Verify the exact configured SFT parent identity."""
    manifest_path = directory / "experiment_manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    adapter = manifest.get("adapter")

    if not isinstance(adapter, dict):
        raise RuntimeError("Missing adapter section in experiment manifest")

    actual = {
        "experiment_id": manifest.get("experiment_id"),
        "method": manifest.get("method"),
        "adapter_fingerprint": adapter.get("fingerprint"),
        "manifest_fingerprint": manifest.get("manifest_fingerprint"),
        "base_model": manifest.get("base_model"),
    }

    for key in (
        "experiment_id",
        "method",
        "adapter_fingerprint",
        "manifest_fingerprint",
        "base_model",
    ):
        if actual[key] != expected[key]:
            raise RuntimeError(
                f"SFT parent identity mismatch: {key}; "
                f"expected={expected[key]!r}; "
                f"actual={actual[key]!r}"
            )

    if actual["method"] != "sft":
        raise RuntimeError("Expected a supervised fine-tuned parent")

    return {
        **actual,
        "passed": True,
    }


def verify_resolved_adapter(
    directory: Path,
    expected_parent: dict,
    expected_inventory: dict[str, str],
) -> tuple[dict, dict]:
    """Verify a complete reconstructed adapter."""
    verify_manifest_directory(directory)

    inventory = verify_file_inventory(
        directory,
        expected_inventory,
    )

    parent = verify_parent_manifest(
        directory,
        expected_parent,
    )

    return inventory, parent


def resolve_verified_adapter(
    source: Path,
    destination: Path,
    expected_parent: dict,
    expected_inventory: dict[str, str],
    *,
    reuse_existing: bool = False,
) -> dict:
    """Reconstruct and verify the distributed SFT adapter."""
    if source.is_symlink() or destination.is_symlink():
        raise RuntimeError("Adapter paths must not be symbolic links")

    source = source.resolve()
    destination = destination.resolve()

    validate_expected_inventory(expected_inventory)

    if not source.is_dir():
        raise FileNotFoundError(source)

    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise RuntimeError("Source and destination overlap")

    for path in source.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(f"Unexpected symbolic link: {path}")

    if destination.exists():
        if not reuse_existing:
            raise FileExistsError(destination)

        inventory, parent = verify_resolved_adapter(
            destination,
            expected_parent,
            expected_inventory,
        )

        return {
            "schema_version": 1,
            "source": str(source),
            "resolved_path": str(destination),
            "archive_extracted": False,
            "reused_existing": True,
            "inventory": inventory,
            "parent": parent,
            "passed": True,
        }

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".verified-sft-",
        dir=destination.parent,
    ) as temporary:
        staged = Path(temporary) / "adapter"

        shutil.copytree(
            source,
            staged,
        )

        archive = staged / "manifests.zip"

        archive_extracted = archive.is_file()

        if archive_extracted:
            extract_manifest_archive(
                archive,
                staged,
            )

            archive.unlink()

        for name in IGNORED_FILES:
            path = staged / name

            if path.is_file():
                path.unlink()

        inventory, parent = verify_resolved_adapter(
            staged,
            expected_parent,
            expected_inventory,
        )

        if destination.exists():
            raise FileExistsError(destination)

        staged.rename(destination)

    return {
        "schema_version": 1,
        "source": str(source),
        "resolved_path": str(destination),
        "archive_extracted": archive_extracted,
        "reused_existing": False,
        "inventory": inventory,
        "parent": parent,
        "passed": True,
    }
