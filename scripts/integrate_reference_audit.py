import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK = ROOT / "notebooks/03_dpo_training.ipynb"
MODULE = ROOT / "src/alignlab/reference_audit.py"

MARKER = "# ALIGNLAB_REFERENCE_AUDIT_V1"

CHECKS = """
reference_configuration_audit = verify_reference_configuration(
    trainer
)

reference_switching_audit = verify_reference_switching(
    trainer,
    model,
)

reference_behavior_audit = verify_reference_behavior(
    trainer,
    model,
    tokenizer,
)

reference_audit = {
    "configuration": reference_configuration_audit,
    "switching": reference_switching_audit,
    "behavior": reference_behavior_audit,
    "passed": True,
}

print("Reference audit:", reference_audit)
"""


def make_cell(source: str) -> dict:
    """Create a syntax-validated notebook cell."""
    ast.parse(source)

    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def update_cell(cell: dict, source: str) -> None:
    """Update notebook code and remove stale outputs."""
    ast.parse(source)

    cell["source"] = source.splitlines(keepends=True)
    cell["outputs"] = []
    cell["execution_count"] = None


def extract_functions(source: str) -> str:
    """Extract functions without duplicating notebook imports."""
    tree = ast.parse(source)

    functions = [
        ast.get_source_segment(source, node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    ]

    if not functions or any(item is None for item in functions):
        raise RuntimeError("Reference audit functions not found")

    return "\n\n".join(functions)


def integrate(notebook: dict, module_source: str) -> dict:
    """Insert behavioral checks before DPO training."""
    combined = "\n".join("".join(cell["source"]) for cell in notebook["cells"])

    if MARKER in combined:
        print("Reference audit already integrated.")
        return notebook

    if "# ALIGNLAB_TRAINING_AUDIT_V1" not in combined:
        raise RuntimeError("Integrate training audit first")

    cells = []
    insertions = 0
    report_updates = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            cells.append(cell)
            continue

        source = "".join(cell["source"])

        if "training_audit = {" in source:
            if source.count("training_audit = {") != 1:
                raise RuntimeError("Ambiguous training audit report")

            source = source.replace(
                "training_audit = {",
                'training_audit = {\n    "reference": reference_audit,',
                1,
            )

            update_cell(cell, source)
            report_updates += 1

        cells.append(cell)

        if "trainer.add_callback(training_audit_callback)" in source:
            functions = extract_functions(module_source)

            audit_source = MARKER + "\n\n" + functions + "\n\n" + CHECKS.strip() + "\n"

            cells.append(make_cell(audit_source))
            insertions += 1

    if (insertions, report_updates) != (1, 1):
        raise RuntimeError(
            f"Unexpected notebook structure: insertions={insertions}, reports={report_updates}"
        )

    notebook["cells"] = cells

    return notebook


def main() -> None:
    """Apply reference audit integration."""
    module_source = MODULE.read_text(encoding="utf-8")
    ast.parse(module_source)

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    notebook = integrate(
        notebook,
        module_source,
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
    print("Reference audit integration complete.")


if __name__ == "__main__":
    main()
