import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
REVISIONS = ROOT / "configs/model-revisions.json"

MODEL_ID = "Qwen/Qwen3-1.7B"

MODEL_MARKER = "# ALIGNLAB_MODEL_PROVENANCE_V1"
DATASET_MARKER = "# ALIGNLAB_DATASET_PROVENANCE_V1"

NOTEBOOK_CONFIGS = {
    "01_qlora_finetuning.ipynb": "sft",
    "03_dpo_training.ipynb": "dpo",
    "04_three_way_evaluation.ipynb": "evaluation",
}

MODEL_CLASSES = {
    "AutoTokenizer",
    "AutoModelForCausalLM",
}


def load_revision() -> str:
    """Load and validate the pinned base model revision."""
    if not REVISIONS.is_file():
        raise FileNotFoundError(REVISIONS)

    config = json.loads(REVISIONS.read_text(encoding="utf-8"))

    revision = config["models"][MODEL_ID]

    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"Invalid immutable model revision: {revision}")

    return revision


def load_sources(path: Path) -> list[str]:
    """Load Python code cells from a notebook."""
    if not path.is_file():
        raise FileNotFoundError(path)

    notebook = json.loads(path.read_text(encoding="utf-8"))

    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def check_model_loads(
    sources: list[str],
    filename: str,
) -> dict[str, int]:
    """Validate pinned tokenizer and model-loading calls."""
    counts = {
        "AutoTokenizer": 0,
        "AutoModelForCausalLM": 0,
    }

    for source in sources:
        if "from_pretrained" not in source:
            continue

        tree = ast.parse(source)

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

            if class_name not in MODEL_CLASSES:
                continue

            if not node.args:
                continue

            first = node.args[0]

            if not isinstance(first, ast.Name):
                continue

            if first.id != "MODEL_ID":
                continue

            revisions = [keyword.value for keyword in node.keywords if keyword.arg == "revision"]

            if len(revisions) != 1:
                raise RuntimeError(
                    f"{filename}: {class_name} must have exactly one revision argument"
                )

            revision = revisions[0]

            if not isinstance(revision, ast.Name) or revision.id != "MODEL_REVISION":
                raise RuntimeError(f"{filename}: unpinned {class_name} call")

            counts[class_name] += 1

    for class_name, count in counts.items():
        if count != 1:
            raise RuntimeError(f"{filename}: expected one {class_name} loading call, found {count}")

    return counts


def check_fingerprint_functions(
    sources: list[str],
    filename: str,
) -> None:
    """Ensure artifact and tensor fingerprint functions are distinct."""
    definitions = {
        "adapter_fingerprint": 0,
        "adapter_tensor_fingerprint": 0,
    }

    for source in sources:
        if "fingerprint" not in source:
            continue

        if "def adapter_" not in source:
            continue

        tree = ast.parse(source)

        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue

            if node.name not in definitions:
                continue

            definitions[node.name] += 1

            expected = 1 if node.name == "adapter_fingerprint" else 2

            arguments = len(node.args.posonlyargs) + len(node.args.args) + len(node.args.kwonlyargs)

            if arguments != expected:
                raise RuntimeError(f"{filename}: invalid signature for {node.name}")

    for name, count in definitions.items():
        if count != 1:
            raise RuntimeError(f"{filename}: expected one definition of {name}, found {count}")


def check_notebook(
    filename: str,
    method: str,
    revision: str,
) -> None:
    """Validate notebook provenance and integration."""
    path = NOTEBOOKS / filename

    sources = load_sources(path)
    combined = "\n".join(sources)

    if combined.count(MODEL_MARKER) != 1:
        raise RuntimeError(f"{filename}: invalid model provenance marker count")

    if combined.count(DATASET_MARKER) != 1:
        raise RuntimeError(f"{filename}: invalid dataset provenance marker count")

    revision_matches = re.findall(
        r"""(?m)^MODEL_REVISION\s*=\s*["']([a-f0-9]{40})["']""",
        combined,
    )

    if revision_matches != [revision]:
        raise RuntimeError(f"{filename}: model revision mismatch")

    check_model_loads(sources, filename)

    if method in {"sft", "dpo"}:
        required = (
            "experiment_manifest = create_experiment_manifest(",
            "experiment_manifest_path = save_experiment_manifest(",
            "integrity_report = verify_adapter(",
            "dataset_manifests",
        )

        for marker in required:
            if marker not in combined:
                raise RuntimeError(f"{filename}: missing {marker}")

    if method == "dpo":
        required = (
            "parent_provenance = inspect_adapter_provenance(",
            "PARENT_ADAPTER_HASH = parent_provenance",
        )

        for marker in required:
            if marker not in combined:
                raise RuntimeError(f"{filename}: missing DPO lineage check")

    if method == "evaluation":
        check_fingerprint_functions(
            sources,
            filename,
        )

        required = (
            '"model_provenance":',
            "sft_provenance =",
            "dpo_provenance =",
            "lineage_report",
            "verify_lineage(",
        )

        for marker in required:
            if marker not in combined:
                raise RuntimeError(f"{filename}: missing evaluation provenance")

    print(f"PASS: {filename}")


def main() -> None:
    """Validate all configured notebooks."""
    revision = load_revision()

    print("AlignLab Model Provenance Checks")
    print(f"Base model: {MODEL_ID}")
    print(f"Pinned revision: {revision}")
    print()

    for filename, method in NOTEBOOK_CONFIGS.items():
        check_notebook(
            filename,
            method,
            revision,
        )

    print()
    print("All model provenance checks passed.")


if __name__ == "__main__":
    main()
