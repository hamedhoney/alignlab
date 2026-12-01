import ast
import json
from pathlib import Path

from alignlab.data.integrity import fingerprint

ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK = ROOT / "notebooks/04_three_way_evaluation.ipynb"
SELECTION = ROOT / "configs/evaluation-selection.json"

MARKER = "# ALIGNLAB_CLEAN_EVALUATION_V1"
BENCHMARK_ID = "ultrafeedback-clean-v1"
EXPECTED_COUNT = 500

VERIFY_CODE = """
selection_payload = {
    key: value
    for key, value in EVALUATION_SELECTION.items()
    if key != "selection_fingerprint"
}

if fingerprint(selection_payload) != EVALUATION_SELECTION[
    "selection_fingerprint"
]:
    raise RuntimeError("Invalid evaluation selection fingerprint")

if EVALUATION_SELECTION["dataset_id"] != DATASET_PROVENANCE_ID:
    raise RuntimeError("Evaluation dataset mismatch")

if EVALUATION_SELECTION["dataset_revision"] != DATASET_PROVENANCE_REVISION:
    raise RuntimeError("Evaluation dataset revision mismatch")

if EVALUATION_SELECTION["seed"] != SEED:
    raise RuntimeError("Evaluation seed mismatch")

if EVALUATION_SELECTION["source_split"] != "test":
    raise RuntimeError("Evaluation source split mismatch")

selected_indices = EVALUATION_SELECTION["selected_indices"]

if len(selected_indices) != EVAL_COUNT:
    raise RuntimeError("Evaluation selection count mismatch")

if len(set(selected_indices)) != EVAL_COUNT:
    raise RuntimeError("Duplicate evaluation indices")

if any(
    type(index) is not int
    or index < 0
    or index >= len(raw)
    for index in selected_indices
):
    raise RuntimeError("Invalid evaluation selection index")

heldout = raw.select(selected_indices)
"""

CONTENT_CHECK = """
selected_records = [
    from_preference(row)
    for row in pairs
]

actual_record_hashes = [
    record.record_hash
    for record in selected_records
]

actual_prompt_hashes = [
    record.prompt_hash
    for record in selected_records
]

if actual_record_hashes != EVALUATION_SELECTION["record_hashes"]:
    raise RuntimeError("Evaluation record fingerprints do not match audit")

if actual_prompt_hashes != EVALUATION_SELECTION["prompt_hashes"]:
    raise RuntimeError("Evaluation prompt fingerprints do not match audit")

print("Verified benchmark:", EVALUATION_SELECTION["benchmark_id"])
print("Verified examples:", len(selected_records))
print(
    "Selection fingerprint:",
    EVALUATION_SELECTION["selection_fingerprint"],
)
"""

REPORT_FIELDS = """
    "benchmark_id": EVALUATION_SELECTION["benchmark_id"],
    "evaluation_selection": EVALUATION_SELECTION,
"""


def replace_once(source: str, old: str, new: str) -> str:
    """Replace exactly one expected notebook marker."""
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one marker: {old}")

    return source.replace(old, new, 1)


def load_selection() -> dict:
    """Load and validate the audited evaluation selection."""
    if not SELECTION.is_file():
        raise FileNotFoundError(
            "Download evaluation_selection.json from the "
            "Dataset Integrity Audit workflow and save it "
            "as configs/evaluation-selection.json"
        )

    selection = json.loads(SELECTION.read_text(encoding="utf-8"))

    payload = {key: value for key, value in selection.items() if key != "selection_fingerprint"}

    if fingerprint(payload) != selection.get("selection_fingerprint"):
        raise RuntimeError("Invalid selection manifest fingerprint")

    if selection.get("benchmark_id") != BENCHMARK_ID:
        raise RuntimeError("Unexpected benchmark identifier")

    if selection.get("selected_count") != EXPECTED_COUNT:
        raise RuntimeError(f"Expected exactly {EXPECTED_COUNT} selected examples")

    indices = selection["selected_indices"]

    if len(indices) != EXPECTED_COUNT:
        raise RuntimeError("Invalid selection index count")

    if any(type(index) is not int or index < 0 for index in indices):
        raise RuntimeError("Invalid selection indices")

    if len(set(indices)) != EXPECTED_COUNT:
        raise RuntimeError("Duplicate selection indices")

    for field in ("record_hashes", "prompt_hashes"):
        if len(selection[field]) != EXPECTED_COUNT:
            raise RuntimeError(f"Invalid {field} count")

    return selection


def render_selection(selection: dict) -> str:
    """Embed JSON metadata within Ruff line-length limits."""
    payload = json.dumps(
        selection,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    chunk_size = 60

    chunks = [payload[index : index + chunk_size] for index in range(0, len(payload), chunk_size)]

    source = (
        "EVALUATION_SELECTION = json.loads(\n"
        + "".join(f"    {chunk!r}\n" for chunk in chunks)
        + ")\n"
    )

    tree = ast.parse(source)

    assignment = tree.body[0]
    embedded_payload = ast.literal_eval(assignment.value.args[0])

    if json.loads(embedded_payload) != selection:
        raise RuntimeError("Selection serialization mismatch")

    if any(len(line) > 100 for line in source.splitlines()):
        raise RuntimeError("Generated selection exceeds Ruff line-length limit")

    return source


def update_cell(cell: dict, source: str) -> None:
    """Validate and update a notebook code cell."""
    ast.parse(source)

    cell["source"] = source.splitlines(keepends=True)
    cell["outputs"] = []
    cell["execution_count"] = None


def repair_selection_cell(
    source: str,
    selection: dict,
) -> str:
    """Repair an existing embedded selection assignment."""
    tree = ast.parse(source)

    assignments = []

    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue

        if any(
            isinstance(target, ast.Name) and target.id == "EVALUATION_SELECTION"
            for target in node.targets
        ):
            assignments.append(node)

    if len(assignments) != 1:
        raise RuntimeError("Expected exactly one evaluation selection assignment")

    node = assignments[0]

    if isinstance(node.value, ast.Dict):
        existing = ast.literal_eval(node.value)

    elif (
        isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and isinstance(node.value.func.value, ast.Name)
        and node.value.func.value.id == "json"
        and node.value.func.attr == "loads"
        and len(node.value.args) == 1
    ):
        existing = json.loads(ast.literal_eval(node.value.args[0]))

    else:
        raise RuntimeError("Unsupported existing selection representation")

    if existing != selection:
        raise RuntimeError(
            "Existing notebook selection differs from the "
            "audited configuration. Refusing to replace it silently."
        )

    lines = source.splitlines(keepends=True)

    lines[node.lineno - 1 : node.end_lineno] = [render_selection(selection)]

    updated = "".join(lines)

    ast.parse(updated)

    return updated


def repair_notebook(
    notebook: dict,
    selection: dict,
) -> dict:
    """Repair an already-integrated evaluation notebook."""
    repaired = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        source = "".join(cell["source"])

        if MARKER not in source:
            continue

        updated = repair_selection_cell(
            source,
            selection,
        )

        if updated != source:
            update_cell(cell, updated)

        repaired += 1

    if repaired != 1:
        raise RuntimeError(f"Expected one clean evaluation cell, found {repaired}")

    return notebook


def upgrade_notebook(
    notebook: dict,
    selection: dict,
) -> dict:
    """Integrate audited evaluation selection into a fresh notebook."""
    selection_cells = 0
    report_cells = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        source = "".join(cell["source"])
        original = source

        if "heldout = raw.select(" in source:
            prefix = f"{MARKER}\n" + render_selection(selection) + "\n"

            source = replace_once(
                source,
                "heldout = raw.select(range(EVAL_START, EVAL_START + EVAL_COUNT))",
                VERIFY_CODE.strip(),
            )

            source = replace_once(
                source,
                "pairs = [parse_pair(row) for row in heldout]",
                ("pairs = [parse_pair(row) for row in heldout]\n\n" + CONTENT_CHECK.strip()),
            )

            source = prefix + source
            selection_cells += 1

        if '"evaluation_schema_version": 3' in source:
            source = replace_once(
                source,
                "report = {",
                "report = {" + REPORT_FIELDS,
            )

            source = replace_once(
                source,
                '"selection": f"shuffle(seed={SEED})[{EVAL_START}:{EVAL_START + EVAL_COUNT}]",',
                '"selection": EVALUATION_SELECTION["benchmark_id"],',
            )

            report_cells += 1

        if source != original:
            update_cell(cell, source)

    if (selection_cells, report_cells) != (1, 1):
        raise RuntimeError(
            f"Unexpected notebook structure: selection={selection_cells}, reports={report_cells}"
        )

    return notebook


def validate_notebook(notebook: dict) -> None:
    """Validate required clean benchmark integration markers."""
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]

    combined = "\n".join(sources)

    if combined.count(MARKER) != 1:
        raise RuntimeError("Invalid clean evaluation marker count")

    required = (
        "EVALUATION_SELECTION = json.loads(",
        "heldout = raw.select(selected_indices)",
        "actual_record_hashes",
        "actual_prompt_hashes",
        '"benchmark_id": EVALUATION_SELECTION',
        '"evaluation_selection": EVALUATION_SELECTION',
    )

    for marker in required:
        if marker not in combined:
            raise RuntimeError(f"Missing evaluation integration marker: {marker}")


def main() -> None:
    """Integrate or repair the contamination-controlled benchmark."""
    selection = load_selection()

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    already_integrated = any(MARKER in "".join(cell["source"]) for cell in notebook["cells"])

    if already_integrated:
        print("Repairing existing clean evaluation integration.")

        notebook = repair_notebook(
            notebook,
            selection,
        )

    else:
        print("Integrating clean evaluation benchmark.")

        notebook = upgrade_notebook(
            notebook,
            selection,
        )

    validate_notebook(notebook)

    NOTEBOOK.write_text(
        json.dumps(
            notebook,
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Updated: {NOTEBOOK}")
    print("Benchmark:", selection["benchmark_id"])
    print("Selection:", selection["selection_fingerprint"])
    print("Selected examples:", selection["selected_count"])
    print("Retained examples:", selection["retained_count"])
    print("Excluded examples:", selection["excluded_count"])
    print("Replacement examples:", selection["replacement_count"])
    print("Clean evaluation integration complete.")


if __name__ == "__main__":
    main()
