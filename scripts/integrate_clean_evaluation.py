import ast
import json
from pathlib import Path

from alignlab.data.integrity import fingerprint

ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK = ROOT / "notebooks/04_three_way_evaluation.ipynb"

SELECTION = ROOT / "configs/evaluation-selection.json"

MARKER = "# ALIGNLAB_CLEAN_EVALUATION_V1"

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
    """Replace one expected notebook marker."""
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one marker: {old}")

    return source.replace(old, new, 1)


def main() -> None:
    """Embed the audited selection and verify notebook structure."""
    if not SELECTION.is_file():
        raise FileNotFoundError(
            "Download evaluation_selection.json from the "
            "Dataset Integrity Audit workflow and save it "
            "as configs/evaluation-selection.json"
        )

    selection = json.loads(SELECTION.read_text(encoding="utf-8"))

    payload = {key: value for key, value in selection.items() if key != "selection_fingerprint"}

    if fingerprint(payload) != selection.get("selection_fingerprint"):
        raise RuntimeError("Invalid selection manifest")

    if selection.get("selected_count") != 500:
        raise RuntimeError("Expected exactly 500 selected examples")

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    selection_cells = 0
    report_cells = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        source = "".join(cell["source"])
        original = source

        if MARKER in source:
            raise RuntimeError("Clean evaluation already integrated")

        if "heldout = raw.select(" in source:
            prefix = f"{MARKER}\nEVALUATION_SELECTION = {selection!r}\n\n"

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
            ast.parse(source)

            cell["source"] = source.splitlines(keepends=True)
            cell["outputs"] = []
            cell["execution_count"] = None

    if (selection_cells, report_cells) != (1, 1):
        raise RuntimeError(
            f"Unexpected notebook structure: selection={selection_cells}, reports={report_cells}"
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

    print(f"Updated: {NOTEBOOK}")
    print("Benchmark:", selection["benchmark_id"])
    print("Selection:", selection["selection_fingerprint"])


if __name__ == "__main__":
    main()
