import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK = ROOT / "notebooks/04_three_way_evaluation.ipynb"

SUPPORTED_LENGTHS = (512, 1024, 2048, 4096)

BENCHMARK_ID = "ultrafeedback-clean-v1"


def replace_assignment(
    source: str,
    variable: str,
    value: int,
) -> tuple[str, int]:
    """Replace a top-level integer assignment."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)

    matches = []

    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue

        if any(isinstance(target, ast.Name) and target.id == variable for target in node.targets):
            matches.append(node)

    for node in reversed(matches):
        lines[node.lineno - 1 : node.end_lineno] = [f"{variable} = {value}\n"]

    updated = "".join(lines)
    ast.parse(updated)

    return updated, len(matches)


def configure_notebook(
    notebook: dict,
    max_length: int,
) -> dict:
    """Configure evaluation length without changing the benchmark."""
    if max_length not in SUPPORTED_LENGTHS:
        raise ValueError(f"Unsupported context length: {max_length}")

    assignments = 0

    combined = "\n".join("".join(cell["source"]) for cell in notebook["cells"])

    if "# ALIGNLAB_CLEAN_EVALUATION_V1" not in combined:
        raise RuntimeError("Clean evaluation must be integrated first")

    if "# ALIGNLAB_MODEL_PROVENANCE_V1" not in combined:
        raise RuntimeError("Model provenance must be integrated first")

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        source = "".join(cell["source"])

        if "MAX_LENGTH" not in source:
            continue

        updated, count = replace_assignment(
            source,
            "MAX_LENGTH",
            max_length,
        )

        assignments += count

        if updated != source:
            cell["source"] = updated.splitlines(keepends=True)
            cell["outputs"] = []
            cell["execution_count"] = None

    if assignments != 1:
        raise RuntimeError(f"Expected exactly one MAX_LENGTH assignment, found {assignments}")

    return notebook


def main() -> None:
    """Configure an evaluation notebook."""
    parser = argparse.ArgumentParser(description="Configure AlignLab context-length evaluation.")

    parser.add_argument(
        "--max-length",
        type=int,
        choices=SUPPORTED_LENGTHS,
        required=True,
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=NOTEBOOK,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=NOTEBOOK,
    )

    args = parser.parse_args()

    notebook = json.loads(args.input.read_text(encoding="utf-8"))

    notebook = configure_notebook(
        notebook,
        args.max_length,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            notebook,
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Configured: {args.output}")
    print(f"Benchmark: {BENCHMARK_ID}")
    print(f"Maximum sequence length: {args.max_length}")
    print(f"Experiment: context-{args.max_length}")


if __name__ == "__main__":
    main()
