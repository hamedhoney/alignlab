import ast
import hashlib
import inspect
import json
from copy import deepcopy
from pathlib import Path

from alignlab.data.dpo_selection import (
    canonical_hash,
    manifest_prompt_hashes,
    manifest_record_hashes,
    verify_selection,
)
from alignlab.data.integrity import verify_manifest
from alignlab.data.preference_conversion import convert

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/dpo-dataset-selection"

MARKER = "# ALIGNLAB_FROZEN_DPO_DATASET_V1"

REQUIRED_ARTIFACTS = {
    "selection.json",
    "training_manifest.json",
    "validation_manifest.json",
    "benchmark_manifest.json",
    "parent_training_manifest.json",
    "parent_validation_manifest.json",
}


def load_json(path):
    """Load a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path):
    """Fingerprint a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inventory(directory):
    """Verify all required frozen dataset artifacts."""
    inventory = load_json(directory / "artifact_inventory.json")

    if set(inventory) != REQUIRED_ARTIFACTS:
        raise ValueError("Unexpected selection artifact inventory")

    for name, expected in inventory.items():
        path = directory / name

        if not path.is_file():
            raise ValueError(f"Missing selection artifact: {name}")

        if sha256_file(path) != expected:
            raise ValueError(f"Artifact fingerprint mismatch: {name}")

    return inventory


def verify_parent(selection, parent_id, parent):
    """Verify that the selection belongs to the exact SFT parent."""
    expected = selection["parent"]

    if expected["model_id"] != parent_id:
        raise ValueError("Selection parent ID mismatch")

    for key in (
        "experiment_id",
        "repository",
        "revision",
        "adapter_fingerprint",
        "manifest_fingerprint",
    ):
        if expected[key] != parent[key]:
            raise ValueError(f"Selection parent mismatch: {key}")


def verify_split(selection, manifest, name):
    """Verify selected records against their recorded manifest."""
    if not verify_manifest(manifest):
        raise ValueError(f"Invalid manifest: {name}")

    selected = selection[name]["selected"]

    expected_prompts = [item["prompt_hash"] for item in selected]

    expected_records = [item["record_hash"] for item in selected]

    if manifest["num_examples"] != len(selected):
        raise ValueError(f"Manifest count mismatch: {name}")

    if manifest["prompt_hashes"] != expected_prompts:
        raise ValueError(f"Prompt fingerprint mismatch: {name}")

    if manifest["record_hashes"] != expected_records:
        raise ValueError(f"Record fingerprint mismatch: {name}")


def require_disjoint(first, second, name):
    """Reject any exact fingerprint overlap."""
    overlap = set(first) & set(second)

    if overlap:
        raise ValueError(f"Contamination detected: {name}; {len(overlap)} overlaps")


def verify_contamination(selection, manifests):
    """Independently recompute contamination intersections."""
    training = manifests["training"]
    validation = manifests["validation"]
    benchmark = manifests["benchmark"]
    parent_training = manifests["parent_training"]
    parent_validation = manifests["parent_validation"]

    for name, manifest in manifests.items():
        if not verify_manifest(manifest):
            raise ValueError(f"Invalid manifest: {name}")

    verify_split(selection, training, "training")
    verify_split(selection, validation, "validation")

    train_prompts = manifest_prompt_hashes(training)
    eval_prompts = manifest_prompt_hashes(validation)
    benchmark_prompts = manifest_prompt_hashes(benchmark)

    train_records = manifest_record_hashes(training)
    eval_records = manifest_record_hashes(validation)
    benchmark_records = manifest_record_hashes(benchmark)

    parent_train_prompts = manifest_prompt_hashes(parent_training)
    parent_eval_prompts = manifest_prompt_hashes(parent_validation)

    comparisons = [
        (
            train_prompts,
            eval_prompts,
            "training_vs_validation_prompts",
        ),
        (
            train_records,
            eval_records,
            "training_vs_validation_records",
        ),
        (
            train_prompts,
            benchmark_prompts,
            "training_vs_benchmark_prompts",
        ),
        (
            train_records,
            benchmark_records,
            "training_vs_benchmark_records",
        ),
        (
            eval_prompts,
            benchmark_prompts,
            "validation_vs_benchmark_prompts",
        ),
        (
            eval_records,
            benchmark_records,
            "validation_vs_benchmark_records",
        ),
        (
            parent_train_prompts,
            benchmark_prompts,
            "parent_training_vs_benchmark",
        ),
        (
            parent_eval_prompts,
            benchmark_prompts,
            "parent_validation_vs_benchmark",
        ),
        (
            eval_prompts,
            parent_train_prompts,
            "validation_vs_parent_training",
        ),
        (
            eval_prompts,
            parent_eval_prompts,
            "validation_vs_parent_validation",
        ),
    ]

    for first, second, name in comparisons:
        require_disjoint(first, second, name)

    return {
        "comparison_count": len(comparisons),
        "passed": True,
    }


def load_frozen_selection(
    parent_id,
    parent,
    config,
    results=RESULTS,
):
    """Load and independently validate a frozen selection."""
    pointer = load_json(results / parent_id / "latest.json")

    if pointer.get("passed") is not True:
        raise ValueError("Frozen dataset preparation failed")

    if pointer["parent_id"] != parent_id:
        raise ValueError("Frozen dataset parent mismatch")

    fingerprint = pointer["selection_fingerprint"]

    if len(fingerprint) != 64:
        raise ValueError("Invalid selection fingerprint")

    if any(char not in "0123456789abcdef" for char in fingerprint):
        raise ValueError("Invalid selection fingerprint")

    directory = results / parent_id / fingerprint

    inventory = verify_inventory(directory)

    selection = load_json(directory / "selection.json")

    verify_selection(selection)

    if selection["selection_fingerprint"] != fingerprint:
        raise ValueError("Selection pointer fingerprint mismatch")

    verify_parent(selection, parent_id, parent)

    for split in ("training", "validation"):
        actual = selection[split]["selected_count"]
        expected = config[f"{split}_examples"]

        if actual != expected:
            raise ValueError(f"Frozen dataset size mismatch: {split}")

    if selection["seed"] != config["seed"]:
        raise ValueError("Frozen dataset seed mismatch")

    manifests = {
        name: load_json(directory / f"{name}_manifest.json")
        for name in (
            "training",
            "validation",
            "benchmark",
            "parent_training",
            "parent_validation",
        )
    }

    audit = verify_contamination(selection, manifests)

    return {
        "selection": selection,
        "inventory": inventory,
        "audit": audit,
    }


def build_experiment_fingerprint(
    parent,
    config,
    parent_inventory,
    selection,
):
    """Bind experiment identity to its frozen dataset."""
    return canonical_hash(
        {
            "parent": parent,
            "configuration": config,
            "parent_inventory": parent_inventory,
            "selection_fingerprint": selection["selection_fingerprint"],
        }
    )


def render_assignment(name, payload):
    """Render JSON as a Ruff-compatible Python assignment."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    chunks = [encoded[index : index + 60] for index in range(0, len(encoded), 60)]

    lines = [
        f"{name} = json.loads(",
        *[f"    {chunk!r}" for chunk in chunks],
        ")",
    ]

    return "\n".join(lines) + "\n"


RUNTIME_CODE = """
def verify_frozen_rows(dataset, split_name):
    selected = FROZEN_DPO_SELECTION[split_name]["selected"]

    indices = [item["index"] for item in selected]

    if len(indices) != len(set(indices)):
        raise RuntimeError("Duplicate frozen dataset index")

    if any(index < 0 or index >= len(dataset) for index in indices):
        raise RuntimeError("Frozen dataset index out of bounds")

    rows = dataset.select(indices)

    manifest = build_manifest(
        [from_preference(row) for row in rows],
        FROZEN_DPO_SELECTION["dataset_id"],
        FROZEN_DPO_SELECTION["source_split"],
        FROZEN_DPO_SELECTION["dataset_revision"],
        FROZEN_DPO_SELECTION["seed"],
        f"frozen_dpo_{split_name}",
    )

    if not verify_manifest(manifest):
        raise RuntimeError("Runtime dataset manifest verification failed")

    expected_prompts = [
        item["prompt_hash"] for item in selected
    ]

    expected_records = [
        item["record_hash"] for item in selected
    ]

    if manifest["prompt_hashes"] != expected_prompts:
        raise RuntimeError("Frozen prompt fingerprint mismatch")

    if manifest["record_hashes"] != expected_records:
        raise RuntimeError("Frozen record fingerprint mismatch")

    return rows


def convert_frozen_rows(rows, split_name):
    converted = rows.map(
        convert,
        remove_columns=rows.column_names,
    )

    if "valid" in converted.column_names:
        invalid = [
            item["index"]
            for item, valid in zip(
                FROZEN_DPO_SELECTION[split_name]["selected"],
                converted["valid"],
                strict=True,
            )
            if not valid
        ]
        if invalid:
            raise RuntimeError(
                f"Invalid preference records in {split_name}: source indices {invalid[:20]}"
            )

        converted = converted.remove_columns("valid")

    for row in converted:
        if not row["prompt"]:
            raise RuntimeError("Empty frozen preference prompt")

        if not row["chosen"] or not row["rejected"]:
            raise RuntimeError("Empty frozen preference response")

        if row["chosen"] == row["rejected"]:
            raise RuntimeError("Identical frozen preference responses")

    if len(converted) != len(rows):
        raise RuntimeError("Frozen dataset size changed during conversion")

    manifest = build_manifest(
        [from_preference(row) for row in converted],
        FROZEN_DPO_SELECTION["dataset_id"],
        FROZEN_DPO_SELECTION["source_split"],
        FROZEN_DPO_SELECTION["dataset_revision"],
        FROZEN_DPO_SELECTION["seed"],
        f"converted_dpo_{split_name}",
    )

    expected = FROZEN_DPO_SELECTION[split_name]["selected"]

    if manifest["prompt_hashes"] != [
        item["prompt_hash"] for item in expected
    ]:
        raise RuntimeError("Converted prompt identity mismatch")

    if manifest["record_hashes"] != [
        item["record_hash"] for item in expected
    ]:
        raise RuntimeError("Converted record identity mismatch")

    return converted


if DATASET_PROVENANCE_ID != FROZEN_DPO_SELECTION["dataset_id"]:
    raise RuntimeError("Frozen dataset ID mismatch")

if DATASET_PROVENANCE_REVISION != FROZEN_DPO_SELECTION["dataset_revision"]:
    raise RuntimeError("Frozen dataset revision mismatch")

train_rows = verify_frozen_rows(train_raw, "training")
validation_rows = verify_frozen_rows(train_raw, "validation")

train_dataset = convert_frozen_rows(train_rows, "training")
eval_dataset = convert_frozen_rows(validation_rows, "validation")

if len(train_dataset) != MAX_TRAIN:
    raise RuntimeError("Frozen training dataset size mismatch")

if len(eval_dataset) != MAX_EVAL:
    raise RuntimeError("Frozen validation dataset size mismatch")

FROZEN_DPO_RUNTIME_VERIFICATION = {
    "schema_version": 1,
    "selection_fingerprint": FROZEN_DPO_SELECTION["selection_fingerprint"],
    "training_examples": len(train_dataset),
    "validation_examples": len(eval_dataset),
    "ordered_prompt_fingerprints_verified": True,
    "ordered_record_fingerprints_verified": True,
    "passed": True,
}

(OUTPUT_DIR / "frozen_dataset_verification.json").write_text(
    json.dumps(
        FROZEN_DPO_RUNTIME_VERIFICATION,
        indent=2,
        allow_nan=False,
    ) + "\\n",
    encoding="utf-8",
)

print("Frozen DPO dataset verified.")
print("Training:", len(train_dataset))
print("Validation:", len(eval_dataset))
"""


def render_runtime(selection):
    """Render the frozen selection and runtime checks."""
    return (
        MARKER
        + "\n\n"
        + render_assignment(
            "FROZEN_DPO_SELECTION",
            selection,
        )
        + "\n"
        + RUNTIME_CODE.strip()
        + "\n"
    )


def integrate_dataset(notebook, selection):
    """Replace notebook sampling with frozen dataset selection."""
    notebook = deepcopy(notebook)

    replacements = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        source = "".join(cell["source"])

        if MARKER in source:
            raise ValueError("Frozen dataset already integrated")

        if "processed = train_raw.map(" not in source:
            continue

        tree = ast.parse(source)

        matches = []

        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue

            if any(
                isinstance(target, ast.Name) and target.id == "processed" for target in node.targets
            ):
                matches.append(node)

        if not matches:
            raise RuntimeError("Dataset processing assignment missing")

        start = matches[0].lineno - 1

        lines = source.splitlines(keepends=True)

        converters = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "convert"
        ]
        if len(converters) != 1:
            raise RuntimeError("Expected exactly one preference converter")
        converter = converters[0]
        if converter.end_lineno is None or converter.end_lineno > start:
            raise RuntimeError("Unexpected preference converter location")
        prefix = (
            "".join(lines[: converter.lineno - 1])
            + inspect.getsource(convert)
            + "".join(lines[converter.end_lineno : start])
        )

        updated = prefix.rstrip() + "\n\n" + render_runtime(selection)

        ast.parse(updated)

        cell["source"] = updated.splitlines(keepends=True)

        replacements += 1

    if replacements != 1:
        raise RuntimeError(f"Expected one dataset processing cell, found {replacements}")

    return notebook


def update_experiment_identity(notebook, fingerprint):
    """Replace the staged experiment fingerprint."""
    notebook = deepcopy(notebook)

    count = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        source = "".join(cell["source"])

        if "DPO_EXPERIMENT_FINGERPRINT =" not in source:
            continue

        tree = ast.parse(source)

        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue

            if not any(
                isinstance(target, ast.Name) and target.id == "DPO_EXPERIMENT_FINGERPRINT"
                for target in node.targets
            ):
                continue

            lines = source.splitlines(keepends=True)

            lines[node.lineno - 1 : node.end_lineno] = [
                f"DPO_EXPERIMENT_FINGERPRINT = {fingerprint!r}\n"
            ]

            updated = "".join(lines)

            ast.parse(updated)

            cell["source"] = updated.splitlines(keepends=True)

            count += 1

            break

    if count != 1:
        raise RuntimeError("Expected one experiment fingerprint assignment")

    return notebook


def integrate_preflight(notebook):
    """Require successful frozen dataset verification before training."""
    notebook = deepcopy(notebook)
    count = 0

    guard = "\n".join(
        [
            'if FROZEN_DPO_RUNTIME_VERIFICATION.get("passed") is not True:',
            '    raise RuntimeError("Frozen dataset verification failed")',
            "",
            "",
        ]
    )

    marker = "dpo_preflight = {"

    insertion = "\n".join(
        [
            marker,
            '    "frozen_dataset_verification": FROZEN_DPO_RUNTIME_VERIFICATION,',
        ]
    )

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        source = "".join(cell["source"])

        if marker not in source:
            continue

        if source.count(marker) != 1:
            raise RuntimeError("Duplicate DPO preflight assignment")

        if '"frozen_dataset_verification":' in source:
            raise RuntimeError("Frozen preflight already integrated")

        updated = guard + source.replace(
            marker,
            insertion,
            1,
        )

        ast.parse(updated)

        cell["source"] = updated.splitlines(keepends=True)
        count += 1

    if count != 1:
        raise RuntimeError("Expected one DPO preflight cell")

    return notebook


def validate_frozen_notebook(notebook):
    """Validate frozen dataset execution ordering."""
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]

    combined = "\n".join(sources)

    markers = (
        MARKER,
        "FROZEN_DPO_RUNTIME_VERIFICATION = {",
        "dpo_preflight = {",
        "trainer.train()",
        "dpo_experiment_report = {",
    )

    for marker in markers:
        if combined.count(marker) != 1:
            raise RuntimeError(f"Invalid notebook marker: {marker}")

    positions = [combined.index(marker) for marker in markers]

    if positions != sorted(positions):
        raise RuntimeError("Invalid frozen dataset execution order")

    if "processed = train_raw.map(" in combined:
        raise RuntimeError("Legacy dataset sampling remains enabled")

    return True
