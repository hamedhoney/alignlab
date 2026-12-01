import json
import zipfile

import pytest

from alignlab.adapter_resolver import (
    adapter_file_inventory,
    extract_manifest_archive,
    resolve_verified_adapter,
    sha256_file,
    validate_expected_inventory,
    verify_file_inventory,
    verify_parent_manifest,
)


def make_parent():
    """Create a synthetic expected SFT parent configuration."""
    return {
        "experiment_id": "sft-test",
        "method": "sft",
        "adapter_fingerprint": "a" * 64,
        "manifest_fingerprint": "b" * 64,
        "base_model": {
            "id": "Qwen/Qwen3-1.7B",
            "revision": "c" * 40,
        },
    }


def make_manifest():
    """Create a manifest matching the actual provenance schema."""
    parent = make_parent()

    return {
        "schema_version": 1,
        "experiment_id": parent["experiment_id"],
        "method": parent["method"],
        "base_model": parent["base_model"],
        "adapter": {
            "fingerprint": parent["adapter_fingerprint"],
        },
        "manifest_fingerprint": parent["manifest_fingerprint"],
    }


def make_adapter(path):
    """Create a synthetic verified adapter directory."""
    path.mkdir(parents=True)

    (path / "adapter_config.json").write_text(
        "{}",
        encoding="utf-8",
    )

    (path / "adapter_model.safetensors").write_bytes(b"synthetic-adapter-weights")

    (path / "experiment_manifest.json").write_text(
        json.dumps(make_manifest()),
        encoding="utf-8",
    )

    manifests = path / "manifests"
    manifests.mkdir()

    for name in (
        "training.json",
        "validation.json",
        "validation_audit.json",
    ):
        (manifests / name).write_text(
            "{}",
            encoding="utf-8",
        )

    return path


def package_manifests(path, include_prefix=False):
    """Package manifest files as Kaggle may package them."""
    manifests = path / "manifests"

    with zipfile.ZipFile(
        path / "manifests.zip",
        "w",
    ) as archive:
        for file in manifests.iterdir():
            name = f"manifests/{file.name}" if include_prefix else file.name

            archive.write(file, name)

    for file in manifests.iterdir():
        file.unlink()

    manifests.rmdir()


def test_sha256(tmp_path):
    path = tmp_path / "test.bin"
    path.write_bytes(b"abc")

    assert sha256_file(path) == ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


def test_valid_inventory(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    result = verify_file_inventory(source, inventory)

    assert result["passed"]
    assert result["file_count"] == 6
    assert not result["missing"]
    assert not result["unexpected"]
    assert not result["modified"]


def test_missing_file_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    (source / "adapter_model.safetensors").unlink()

    with pytest.raises(RuntimeError, match="missing"):
        verify_file_inventory(source, inventory)


def test_modified_file_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    (source / "adapter_model.safetensors").write_bytes(b"modified")

    with pytest.raises(RuntimeError, match="modified"):
        verify_file_inventory(source, inventory)


def test_unexpected_file_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    (source / "unexpected.json").write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="unexpected"):
        verify_file_inventory(source, inventory)


def test_invalid_expected_fingerprint(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    inventory["adapter_config.json"] = "invalid"

    with pytest.raises(RuntimeError, match="SHA-256"):
        validate_expected_inventory(inventory)


def test_missing_required_inventory_entry(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    del inventory["experiment_manifest.json"]

    with pytest.raises(RuntimeError, match="required"):
        validate_expected_inventory(inventory)


def test_invalid_inventory_path(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    inventory["../unsafe.json"] = "a" * 64

    with pytest.raises(RuntimeError, match="Invalid inventory path"):
        validate_expected_inventory(inventory)


def test_valid_parent(tmp_path):
    source = make_adapter(tmp_path / "source")
    parent = make_parent()

    result = verify_parent_manifest(source, parent)

    assert result["passed"]
    assert result["experiment_id"] == parent["experiment_id"]
    assert result["adapter_fingerprint"] == parent["adapter_fingerprint"]
    assert result["manifest_fingerprint"] == parent["manifest_fingerprint"]
    assert result["base_model"] == parent["base_model"]


def test_nested_adapter_fingerprint(tmp_path):
    """Regression test for the actual experiment manifest schema."""
    source = make_adapter(tmp_path / "source")

    manifest = json.loads((source / "experiment_manifest.json").read_text(encoding="utf-8"))

    assert "adapter_fingerprint" not in manifest
    assert manifest["adapter"]["fingerprint"] == "a" * 64

    result = verify_parent_manifest(
        source,
        make_parent(),
    )

    assert result["passed"]
    assert result["adapter_fingerprint"] == "a" * 64


def test_missing_adapter_section_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    manifest = make_manifest()

    del manifest["adapter"]

    (source / "experiment_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="Missing adapter section"):
        verify_parent_manifest(source, make_parent())


def test_invalid_adapter_section_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    manifest = make_manifest()

    manifest["adapter"] = "invalid"

    (source / "experiment_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="Missing adapter section"):
        verify_parent_manifest(source, make_parent())


def test_flat_manifest_rejected(tmp_path):
    """Reject the obsolete flat manifest representation."""
    source = make_adapter(tmp_path / "source")

    (source / "experiment_manifest.json").write_text(
        json.dumps(make_parent()),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="Missing adapter section"):
        verify_parent_manifest(source, make_parent())


def test_wrong_parent_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    parent = make_parent()

    parent["adapter_fingerprint"] = "d" * 64

    with pytest.raises(RuntimeError, match="adapter_fingerprint"):
        verify_parent_manifest(source, parent)


def test_wrong_manifest_fingerprint_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    parent = make_parent()

    parent["manifest_fingerprint"] = "d" * 64

    with pytest.raises(RuntimeError, match="manifest_fingerprint"):
        verify_parent_manifest(source, parent)


def test_wrong_base_model_revision_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    parent = make_parent()

    parent["base_model"]["revision"] = "d" * 40

    with pytest.raises(RuntimeError, match="base_model"):
        verify_parent_manifest(source, parent)


def test_wrong_experiment_id_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    parent = make_parent()

    parent["experiment_id"] = "different-experiment"

    with pytest.raises(RuntimeError, match="experiment_id"):
        verify_parent_manifest(source, parent)


def test_wrong_method_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    manifest = make_manifest()

    manifest["method"] = "dpo"

    (source / "experiment_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="method"):
        verify_parent_manifest(source, make_parent())


def test_unpacked_adapter(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    result = resolve_verified_adapter(
        source,
        tmp_path / "resolved",
        make_parent(),
        inventory,
    )

    assert result["passed"]
    assert not result["archive_extracted"]
    assert not result["reused_existing"]
    assert result["inventory"]["file_count"] == 6


@pytest.mark.parametrize(
    "include_prefix",
    [False, True],
)
def test_packaged_adapter(tmp_path, include_prefix):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    package_manifests(source, include_prefix)

    destination = tmp_path / "resolved"

    result = resolve_verified_adapter(
        source,
        destination,
        make_parent(),
        inventory,
    )

    assert result["passed"]
    assert result["archive_extracted"]
    assert adapter_file_inventory(destination) == inventory
    assert (source / "manifests.zip").is_file()
    assert not (destination / "manifests.zip").exists()


def test_unsafe_archive_rejected(tmp_path):
    archive = tmp_path / "manifests.zip"

    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("../unsafe.json", "{}")

    with pytest.raises(RuntimeError, match="Unsafe"):
        extract_manifest_archive(
            archive,
            tmp_path / "resolved",
        )


def test_absolute_archive_path_rejected(tmp_path):
    archive = tmp_path / "manifests.zip"

    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("/unsafe.json", "{}")

    with pytest.raises(RuntimeError, match="Unsafe"):
        extract_manifest_archive(
            archive,
            tmp_path / "resolved",
        )


def test_existing_destination_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    destination = tmp_path / "resolved"
    destination.mkdir()

    with pytest.raises(FileExistsError):
        resolve_verified_adapter(
            source,
            destination,
            make_parent(),
            adapter_file_inventory(source),
        )


def test_reuse_verified_destination(tmp_path):
    source = make_adapter(tmp_path / "source")
    destination = tmp_path / "resolved"
    inventory = adapter_file_inventory(source)

    first = resolve_verified_adapter(
        source,
        destination,
        make_parent(),
        inventory,
    )

    second = resolve_verified_adapter(
        source,
        destination,
        make_parent(),
        inventory,
        reuse_existing=True,
    )

    assert first["passed"]
    assert not first["reused_existing"]

    assert second["passed"]
    assert second["reused_existing"]
    assert second["resolved_path"] == first["resolved_path"]


def test_reuse_modified_destination_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    destination = tmp_path / "resolved"
    inventory = adapter_file_inventory(source)

    resolve_verified_adapter(
        source,
        destination,
        make_parent(),
        inventory,
    )

    (destination / "adapter_model.safetensors").write_bytes(b"modified")

    with pytest.raises(RuntimeError, match="modified"):
        resolve_verified_adapter(
            source,
            destination,
            make_parent(),
            inventory,
            reuse_existing=True,
        )


def test_failed_resolution_cleanup(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    (source / "adapter_model.safetensors").write_bytes(b"modified")

    destination = tmp_path / "resolved"

    with pytest.raises(RuntimeError):
        resolve_verified_adapter(
            source,
            destination,
            make_parent(),
            inventory,
        )

    assert not destination.exists()


def test_source_remains_unchanged(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    resolve_verified_adapter(
        source,
        tmp_path / "resolved",
        make_parent(),
        inventory,
    )

    assert adapter_file_inventory(source) == inventory


def test_overlapping_destination_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")

    with pytest.raises(RuntimeError, match="overlap"):
        resolve_verified_adapter(
            source,
            source / "resolved",
            make_parent(),
            adapter_file_inventory(source),
        )


def test_missing_manifest_rejected(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    (source / "manifests/training.json").unlink()

    with pytest.raises(RuntimeError, match="Required manifests"):
        resolve_verified_adapter(
            source,
            tmp_path / "resolved",
            make_parent(),
            inventory,
        )


def test_ignored_metadata(tmp_path):
    source = make_adapter(tmp_path / "source")
    inventory = adapter_file_inventory(source)

    (source / "dataset-metadata.json").write_text(
        "{}",
        encoding="utf-8",
    )

    (source / ".gitattributes").write_text(
        "*.safetensors filter=lfs",
        encoding="utf-8",
    )

    assert adapter_file_inventory(source) == inventory

    result = resolve_verified_adapter(
        source,
        tmp_path / "resolved",
        make_parent(),
        inventory,
    )

    assert result["passed"]
    assert result["inventory"]["file_count"] == 6
