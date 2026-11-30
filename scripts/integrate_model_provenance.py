"""Integrate model revision pinning and lineage into notebooks."""

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
PROVENANCE = ROOT / "src/alignlab/provenance.py"
REVISIONS = ROOT / "configs/model-revisions.json"

MODEL_ID = "Qwen/Qwen3-1.7B"
MARKER = "# ALIGNLAB_MODEL_PROVENANCE_V1"
DATASET_MARKER = "# ALIGNLAB_DATASET_PROVENANCE_V1"

NOTEBOOK_CONFIGS = {
    "01_qlora_finetuning.ipynb": "sft",
    "03_dpo_training.ipynb": "dpo",
    "04_three_way_evaluation.ipynb": "evaluation",
}

RESOLVE_ADAPTER = """
def materialize_adapter(source, token):
    path = Path(source)

    if path.is_dir():
        return path

    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=source,
            token=token,
            local_dir="/kaggle/working/resolved_adapters/" + source.replace("/", "--"),
        )
    )


def inspect_adapter_provenance(path):
    path = Path(path)

    if not (path / MANIFEST_NAME).is_file():
        return {
            "status": "legacy_unverified",
            "fingerprint": adapter_fingerprint(path),
        }

    manifest = load_experiment_manifest(path)
    integrity = verify_adapter(path)

    if not integrity["passed"]:
        raise RuntimeError(
            "Adapter integrity verification failed: "
            + str(integrity)
        )

    if manifest["base_model"] != {
        "id": MODEL_ID,
        "revision": MODEL_REVISION,
    }:
        raise RuntimeError(
            "Adapter base model revision mismatch"
        )

    return {
        "status": "verified",
        "fingerprint": manifest["adapter"]["fingerprint"],
        "manifest": manifest,
    }
"""

DPO_PARENT_CHECK = """
sft_local_path = materialize_adapter(
    SFT_SOURCE,
    HF_READ_TOKEN,
)

parent_provenance = inspect_adapter_provenance(
    sft_local_path
)

if parent_provenance["status"] != "verified":
    raise RuntimeError(
        "Verified SFT provenance is required for new DPO training. "
        "Retrain SFT with model provenance enabled."
    )

if parent_provenance["manifest"]["method"] != "sft":
    raise RuntimeError("DPO parent must be an SFT adapter")

SFT_SOURCE = str(sft_local_path)
HF_READ_TOKEN = None

PARENT_ADAPTER_HASH = parent_provenance["fingerprint"]

print("Verified SFT parent:", PARENT_ADAPTER_HASH)
"""

EVALUATION_CHECK = """
sft_local_path = materialize_adapter(
    sft_source,
    sft_token,
)

dpo_local_path = materialize_adapter(
    dpo_source,
    dpo_token,
)

sft_provenance = inspect_adapter_provenance(sft_local_path)
dpo_provenance = inspect_adapter_provenance(dpo_local_path)

if (
    sft_provenance["status"] == "verified"
    and dpo_provenance["status"] == "verified"
):
    lineage_report = verify_lineage(
        sft_local_path,
        dpo_local_path,
    )

    if not lineage_report["passed"]:
        raise RuntimeError(
            "Model lineage verification failed: "
            + str(lineage_report)
        )

    lineage_report["status"] = "verified"
else:
    lineage_report = {
        "status": "legacy_unverified",
        "passed": None,
        "reason": "One or both adapters lack training manifests.",
    }

sft_source = str(sft_local_path)
dpo_source = str(dpo_local_path)

sft_token = None
dpo_token = None

print("Model lineage:", lineage_report)
"""

SAVE_EXPERIMENT = """
experiment_id = (
    EXPERIMENT_METHOD
    + "-"
    + adapter_fingerprint(adapter_dir)[:12]
)

experiment_manifest = create_experiment_manifest(
    experiment_id=experiment_id,
    method=EXPERIMENT_METHOD,
    base_model_id=MODEL_ID,
    base_model_revision=MODEL_REVISION,
    adapter_dir=adapter_dir,
    dataset_manifests={
        name: manifest["manifest_fingerprint"]
        for name, manifest in dataset_manifests.items()
    },
    training_config=trainer.args.to_dict(),
    seed=SEED,
    parent_adapter_hash=PARENT_ADAPTER_HASH,
)

experiment_manifest_path = save_experiment_manifest(
    experiment_manifest,
    adapter_dir,
)

integrity_report = verify_adapter(adapter_dir)

if not integrity_report["passed"]:
    raise RuntimeError(
        "Saved adapter failed integrity verification"
    )

print("Experiment manifest:", experiment_manifest_path)
print("Adapter fingerprint:", integrity_report["actual_fingerprint"])
"""

EVALUATION_REPORT = """
    "model_provenance": {
        "base_model_id": MODEL_ID,
        "base_model_revision": MODEL_REVISION,
        "sft": {
            "status": sft_provenance["status"],
            "fingerprint": sft_provenance["fingerprint"],
        },
        "dpo": {
            "status": dpo_provenance["status"],
            "fingerprint": dpo_provenance["fingerprint"],
        },
        "lineage": lineage_report,
    },
"""


def make_cell(source: str) -> dict:
    """Create a validated notebook code cell."""
    ast.parse(source)

    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def update_cell(cell: dict, source: str) -> None:
    """Replace cell contents and clear stale outputs."""
    ast.parse(source)

    cell["source"] = source.splitlines(keepends=True)
    cell["outputs"] = []
    cell["execution_count"] = None


def pin_model_loads(source: str) -> str:
    """Pin model revisions and format model-loading arguments."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)

    replacements = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if not isinstance(node.func, ast.Attribute):
            continue

        if node.func.attr != "from_pretrained":
            continue

        if not isinstance(node.func.value, ast.Name):
            continue

        class_name = node.func.value.id

        if class_name not in {
            "AutoTokenizer",
            "AutoModelForCausalLM",
        }:
            continue

        if not node.args:
            continue

        first = node.args[0]

        if not isinstance(first, ast.Name):
            continue

        if first.id != "MODEL_ID":
            continue

        node.keywords = [keyword for keyword in node.keywords if keyword.arg != "revision"]

        node.keywords.insert(
            0,
            ast.keyword(
                arg="revision",
                value=ast.Name(
                    id="MODEL_REVISION",
                    ctx=ast.Load(),
                ),
            ),
        )

        arguments = [ast.unparse(argument) for argument in node.args]

        for keyword in node.keywords:
            value = ast.unparse(keyword.value)

            if keyword.arg is None:
                arguments.append(f"**{value}")
            else:
                arguments.append(f"{keyword.arg}={value}")

        start_line = node.lineno - 1
        end_line = node.end_lineno - 1

        first_line = lines[start_line]
        indent = re.match(r"\s*", first_line).group()
        argument_indent = indent + "    "

        call_source = (
            f"{class_name}.from_pretrained(\n"
            + "".join(f"{argument_indent}{argument},\n" for argument in arguments)
            + f"{indent})"
        )

        replacements.append(
            (
                start_line,
                node.col_offset,
                end_line,
                node.end_col_offset,
                call_source,
            )
        )

    for (
        start_line,
        start_column,
        end_line,
        end_column,
        replacement,
    ) in sorted(replacements, reverse=True):
        prefix = lines[start_line][:start_column]
        suffix = lines[end_line][end_column:]

        lines[start_line : end_line + 1] = [prefix + replacement + suffix]

    updated = "".join(lines)
    ast.parse(updated)

    return updated


def rename_tensor_fingerprint(source: str) -> str:
    """Separate tensor fingerprints from artifact fingerprints."""
    source = re.sub(
        r"def adapter_fingerprint\(\s*model\s*,\s*adapter\s*\)",
        "def adapter_tensor_fingerprint(model, adapter)",
        source,
    )

    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)

    replacements = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if not isinstance(node.func, ast.Name):
            continue

        if node.func.id != "adapter_fingerprint":
            continue

        # File fingerprints accept one argument.
        # Tensor fingerprints accept model and adapter.
        if len(node.args) + len(node.keywords) != 2:
            continue

        replacements.append(
            (
                node.func.lineno - 1,
                node.func.col_offset,
                node.func.end_col_offset,
            )
        )

    for line_number, start, end in sorted(
        replacements,
        reverse=True,
    ):
        line = lines[line_number]

        lines[line_number] = line[:start] + "adapter_tensor_fingerprint" + line[end:]

    updated = "".join(lines)
    ast.parse(updated)

    return updated


def build_provenance_cell(
    method: str,
    revision: str,
    provenance_source: str,
) -> dict:
    """Embed the provenance module into a Kaggle notebook."""
    source = (
        provenance_source.rstrip()
        + "\n\n"
        + f"{MARKER}\n"
        + f"MODEL_REVISION = {revision!r}\n"
        + f"EXPERIMENT_METHOD = {method!r}\n"
        + "PARENT_ADAPTER_HASH = None\n"
    )

    if method != "sft":
        source += "\n" + RESOLVE_ADAPTER

    return make_cell(source)


def repair_notebook(
    notebook: dict,
    method: str,
    revision: str,
) -> dict:
    """Repair an existing migration without duplicating cells."""
    marker_count = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        source = "".join(cell["source"])
        original = source

        if MARKER in source:
            marker_count += 1

            revision_match = re.search(
                r"""(?m)^MODEL_REVISION\s*=\s*["']([a-f0-9]{40})["']""",
                source,
            )

            if revision_match is None:
                raise RuntimeError("Existing provenance cell has no valid model revision")

            if revision_match.group(1) != revision:
                raise RuntimeError(
                    "Notebook model revision differs from pinned revision. "
                    "Use an explicit migration for revision changes."
                )

        if (
            "AutoModelForCausalLM.from_pretrained(" in source
            or "AutoTokenizer.from_pretrained(" in source
        ):
            source = pin_model_loads(source)

        if method == "evaluation":
            if "adapter_fingerprint" in source:
                source = rename_tensor_fingerprint(source)

        if source != original:
            update_cell(cell, source)

    if marker_count != 1:
        raise RuntimeError(f"Expected one model provenance cell, found {marker_count}")

    return notebook


def upgrade_notebook(
    filename: str,
    method: str,
    revision: str,
    provenance_source: str,
) -> dict:
    """Upgrade or repair a notebook."""
    path = NOTEBOOKS / filename

    notebook = json.loads(path.read_text(encoding="utf-8"))

    all_source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])

    if MARKER in all_source:
        print(f"Repairing existing migration: {filename}")

        return repair_notebook(
            notebook,
            method,
            revision,
        )

    if DATASET_MARKER not in all_source:
        raise RuntimeError("Dataset provenance must be integrated first: " + filename)

    cells = []
    module_insertions = 0
    model_loads = 0
    checks = 0
    reports = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            cells.append(cell)
            continue

        source = "".join(cell["source"])
        original = source

        if "MODEL_ID =" in source and module_insertions == 0:
            cells.append(
                build_provenance_cell(
                    method,
                    revision,
                    provenance_source,
                )
            )

            module_insertions += 1

        if "AutoModelForCausalLM.from_pretrained(" in source:
            if method == "dpo":
                cells.append(make_cell(DPO_PARENT_CHECK))
                checks += 1

            elif method == "evaluation":
                cells.append(make_cell(EVALUATION_CHECK))
                checks += 1

            model_loads += 1

        if (
            "AutoModelForCausalLM.from_pretrained(" in source
            or "AutoTokenizer.from_pretrained(" in source
        ):
            source = pin_model_loads(source)

        if method == "evaluation":
            if "adapter_fingerprint" in source:
                source = rename_tensor_fingerprint(source)

            if "report = {" in source:
                if '"model_provenance":' not in source:
                    source = source.replace(
                        "report = {",
                        "report = {" + EVALUATION_REPORT,
                        1,
                    )

                reports += 1

        if source != original:
            update_cell(cell, source)

        cells.append(cell)

        if method in {"sft", "dpo"}:
            if "adapter_manifest_dir" in source:
                cells.append(make_cell(SAVE_EXPERIMENT))

                reports += 1

    expected_checks = 0 if method == "sft" else 1

    actual = (
        module_insertions,
        model_loads,
        checks,
        reports,
    )

    expected = (
        1,
        1,
        expected_checks,
        1,
    )

    if actual != expected:
        raise RuntimeError(
            f"Unexpected notebook structure: {filename}; expected={expected}, actual={actual}"
        )

    notebook["cells"] = cells

    return repair_notebook(
        notebook,
        method,
        revision,
    )


def main() -> None:
    """Apply or repair model provenance integration."""
    revisions = json.loads(REVISIONS.read_text(encoding="utf-8"))["models"]

    revision = revisions[MODEL_ID]

    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"Invalid model revision: {revision}")

    provenance_source = PROVENANCE.read_text(encoding="utf-8")

    ast.parse(provenance_source)

    updated = {}

    for filename, method in NOTEBOOK_CONFIGS.items():
        updated[filename] = upgrade_notebook(
            filename,
            method,
            revision,
            provenance_source,
        )

    for filename, notebook in updated.items():
        path = NOTEBOOKS / filename

        path.write_text(
            json.dumps(
                notebook,
                indent=1,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        print(f"Updated: {path}")

    print("Model provenance integration complete.")


if __name__ == "__main__":
    main()
