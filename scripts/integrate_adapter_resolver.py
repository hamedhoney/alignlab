import ast
import json
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK = ROOT / "notebooks/03_dpo_training.ipynb"
MODULE = ROOT / "src/alignlab/adapter_resolver.py"
CONFIG = ROOT / "configs/sft-adapter.json"

DISTRIBUTION_ROOT = ROOT / "results/adapter-distribution"
POINTER = DISTRIBUTION_ROOT / "latest-sft.json"

MARKER = "# ALIGNLAB_VERIFIED_SFT_RESOLVER_V1"

RUNTIME_CODE = """
if not Path(SFT_SOURCE).is_dir():
    raise RuntimeError(
        "Verified DPO training requires a local SFT artifact"
    )

resolved_parent_dir = OUTPUT_DIR / "verified_sft_parent"

parent_resolution = resolve_verified_adapter(
    source=Path(SFT_SOURCE),
    destination=resolved_parent_dir,
    expected_parent=EXPECTED_SFT_PARENT,
    expected_inventory=EXPECTED_SFT_INVENTORY,
    reuse_existing=True,
)

SFT_SOURCE = parent_resolution["resolved_path"]

(OUTPUT_DIR / "parent_resolution.json").write_text(
    json.dumps(parent_resolution, indent=2, allow_nan=False) + "\\n",
    encoding="utf-8",
)

print("Verified SFT parent:", SFT_SOURCE)
print("Parent identity:", parent_resolution["parent"])
print("Verified files:", parent_resolution["inventory"]["file_count"])
print("Archive extracted:", parent_resolution["archive_extracted"])
"""


def load_json(path: Path) -> dict:
    """Load a required JSON artifact."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def load_verified_distribution() -> tuple[dict, dict]:
    """Load the pinned SFT parent and verified file inventory."""
    config = load_json(CONFIG)
    pointer = load_json(POINTER)

    report_path = (ROOT / pointer["report_path"]).resolve()

    if not report_path.is_relative_to(DISTRIBUTION_ROOT.resolve()):
        raise RuntimeError("Invalid distribution report path")

    report = load_json(report_path)

    if report.get("passed") is not True:
        raise RuntimeError("Distribution verification failed")

    if report.get("published") is not True:
        raise RuntimeError("SFT adapter was not published")

    if report.get("dry_run") is not False:
        raise RuntimeError("Distribution was only a dry run")

    if report.get("status") != "verified_distribution":
        raise RuntimeError("Unexpected distribution status")

    if report["source_repository"] != config["repository"]:
        raise RuntimeError("SFT repository mismatch")

    if report["source_revision"] != config["revision"]:
        raise RuntimeError("SFT revision mismatch")

    if report["destination_dataset"] != config["kaggle_dataset"]:
        raise RuntimeError("Kaggle dataset mismatch")

    source = report["source_verification"]
    destination = report["destination_verification"]

    if source != destination:
        raise RuntimeError("Distribution verification mismatch")

    if source.get("passed") is not True:
        raise RuntimeError("Source verification failed")

    for key in (
        "experiment_id",
        "method",
        "adapter_fingerprint",
        "manifest_fingerprint",
        "base_model",
    ):
        if destination[key] != config[key]:
            raise RuntimeError(f"Configured SFT parent mismatch: {key}")

    inventory = report["file_inventory"]

    if len(inventory) != report["file_count"]:
        raise RuntimeError("Distribution inventory count mismatch")

    if not inventory:
        raise RuntimeError("Distribution inventory is empty")

    return config, inventory


def render_string(value: str) -> str:
    """Render a string using short Python literal chunks."""
    chunks = [value[index : index + 40] for index in range(0, len(value), 40)]

    return "".join(f"    {chunk!r}\n" for chunk in chunks)


def render_json_assignment(
    name: str,
    value: dict,
) -> str:
    """Embed JSON without exceeding Ruff line-length limits."""
    payload = json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    source = f"{name} = json.loads(\n" + render_string(payload) + ")\n"

    tree = ast.parse(source)

    embedded = ast.literal_eval(tree.body[0].value.args[0])

    if json.loads(embedded) != value:
        raise RuntimeError("Embedded JSON mismatch")

    return source


def render_module(source: str) -> str:
    """Embed the resolver in an isolated Python namespace."""
    ast.parse(source)

    encoded = (
        "_resolver_namespace = {}\n"
        "_resolver_source = (\n" + render_string(source) + ")\n"
        "exec(_resolver_source, _resolver_namespace)\n"
        "resolve_verified_adapter = "
        '_resolver_namespace["resolve_verified_adapter"]\n'
    )

    tree = ast.parse(encoded)

    embedded = ast.literal_eval(tree.body[1].value)

    if embedded != source:
        raise RuntimeError("Embedded resolver source mismatch")

    return encoded


def is_magic_cell(source: str) -> bool:
    """Identify IPython magic or shell-command cells."""
    for line in source.splitlines():
        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            continue

        return stripped.startswith(("%", "!"))

    return False


def make_cell(source: str) -> dict:
    """Create a syntax-validated notebook code cell."""
    ast.parse(source)

    return {
        "cell_type": "code",
        "id": uuid4().hex[:8],
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def is_source_assignment(node: ast.AST) -> bool:
    """Identify the existing SFT source resolution call."""
    if not isinstance(node, ast.Assign):
        return False

    if not isinstance(node.value, ast.Call):
        return False

    function = node.value.func

    if not isinstance(function, ast.Name):
        return False

    if function.id != "resolve_sft_adapter":
        return False

    for target in node.targets:
        for item in ast.walk(target):
            if isinstance(item, ast.Name):
                if item.id == "SFT_SOURCE":
                    return True

    return False


def normalize_cell_ids(notebook: dict) -> None:
    """Ensure every notebook cell has a unique identifier."""
    used = set()

    for cell in notebook["cells"]:
        cell_id = cell.get("id")

        if not isinstance(cell_id, str) or not cell_id or cell_id in used:
            cell_id = uuid4().hex[:8]

            while cell_id in used:
                cell_id = uuid4().hex[:8]

            cell["id"] = cell_id

        used.add(cell_id)

    notebook["nbformat_minor"] = max(
        notebook.get("nbformat_minor", 0),
        5,
    )


def integrate(
    notebook: dict,
    resolver_source: str,
    config: dict,
    inventory: dict,
) -> dict:
    """Insert or refresh verified SFT parent resolution."""
    embedded = (
        MARKER
        + "\n\n"
        + render_module(resolver_source)
        + "\n"
        + render_json_assignment(
            "EXPECTED_SFT_PARENT",
            config,
        )
        + "\n"
        + render_json_assignment(
            "EXPECTED_SFT_INVENTORY",
            inventory,
        )
        + "\n"
        + RUNTIME_CODE.strip()
        + "\n"
    )

    ast.parse(embedded)

    cells = []
    insertions = 0
    removed = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            cells.append(cell)
            continue

        source = "".join(cell["source"])

        # Remove a previous generated resolver cell.
        if MARKER in source:
            removed += 1
            continue

        # Preserve Kaggle/IPython installation cells.
        if is_magic_cell(source):
            cells.append(cell)
            continue

        if "resolve_sft_adapter()" not in source:
            cells.append(cell)
            continue

        tree = ast.parse(source)

        matches = [node for node in tree.body if is_source_assignment(node)]

        if not matches:
            cells.append(cell)
            continue

        if len(matches) != 1:
            raise RuntimeError("Ambiguous SFT source assignment")

        node = matches[0]
        lines = source.splitlines(keepends=True)

        before = "".join(lines[: node.end_lineno])
        after = "".join(lines[node.end_lineno :])

        cells.append(make_cell(before))
        cells.append(make_cell(embedded))

        if after.strip():
            cells.append(make_cell(after))

        insertions += 1

    if insertions != 1:
        raise RuntimeError(f"Expected one resolver insertion, found {insertions}")

    notebook["cells"] = cells

    normalize_cell_ids(notebook)
    validate_notebook(notebook)

    print("Previous resolver cells replaced:", removed)

    return notebook


def validate_notebook(notebook: dict) -> None:
    """Verify resolver integration and notebook syntax."""
    sources = []

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        source = "".join(cell["source"])

        if is_magic_cell(source):
            continue

        ast.parse(source)
        sources.append(source)

    combined = "\n".join(sources)

    if combined.count(MARKER) != 1:
        raise RuntimeError("Invalid verified resolver marker count")

    required = (
        "EXPECTED_SFT_PARENT =",
        "EXPECTED_SFT_INVENTORY =",
        "parent_resolution = resolve_verified_adapter(",
        'SFT_SOURCE = parent_resolution["resolved_path"]',
    )

    for marker in required:
        if combined.count(marker) != 1:
            raise RuntimeError(f"Invalid resolver integration: {marker}")

    resolver_position = combined.index(MARKER)

    if "PeftModel.from_pretrained(" in combined:
        model_position = combined.index("PeftModel.from_pretrained(")

        if resolver_position >= model_position:
            raise RuntimeError("Resolver must execute before PEFT model loading")

    print("Notebook resolver integration validated.")


def main() -> None:
    """Integrate the exact verified SFT parent resolver."""
    config, inventory = load_verified_distribution()

    if not MODULE.is_file():
        raise FileNotFoundError(f"Resolver module missing: {MODULE}")

    resolver_source = MODULE.read_text(encoding="utf-8")

    notebook = load_json(NOTEBOOK)

    notebook = integrate(
        notebook,
        resolver_source,
        config,
        inventory,
    )

    NOTEBOOK.write_text(
        json.dumps(
            notebook,
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("Updated:", NOTEBOOK)
    print("Expected SFT experiment:", config["experiment_id"])
    print("Expected adapter:", config["adapter_fingerprint"])
    print("Expected files:", len(inventory))
    print("Verified SFT resolver integration complete.")


if __name__ == "__main__":
    main()
