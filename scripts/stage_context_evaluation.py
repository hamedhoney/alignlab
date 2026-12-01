import argparse
import ast
import json
import os
from pathlib import Path

from configure_evaluation import configure_notebook

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "notebooks/04_three_way_evaluation.ipynb"
METADATA = ROOT / "kaggle/three-way/kernel-metadata.json"
RUN_DIR = ROOT / "kaggle/three-way-run"

SUPPORTED_LENGTHS = (512, 1024, 2048, 4096)

KERNEL_ID = "hamedhani/04-alignlab-three-way-evaluation"

EXPECTED_DATASETS = {
    "hamedhani/alignlab-qlora-adapter",
    "hamedhani/alignlab-dpo-adapter",
}


def assign_run_id(notebook: dict, run_id: str) -> None:
    """Replace the unique notebook run identifier."""
    replacements = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        source = "".join(cell["source"])

        if "RUN_ID =" not in source:
            continue

        tree = ast.parse(source)
        lines = source.splitlines(keepends=True)

        for node in reversed(tree.body):
            if not isinstance(node, ast.Assign):
                continue

            if not any(
                isinstance(target, ast.Name)
                and target.id == "RUN_ID"
                for target in node.targets
            ):
                continue

            lines[node.lineno - 1 : node.end_lineno] = [
                f"RUN_ID = {run_id!r}\n"
            ]

            replacements += 1

        updated = "".join(lines)
        ast.parse(updated)

        cell["source"] = updated.splitlines(keepends=True)
        cell["outputs"] = []
        cell["execution_count"] = None

    if replacements != 1:
        raise RuntimeError(
            f"Expected one RUN_ID assignment, found {replacements}"
        )


def main() -> None:
    """Stage a context-specific evaluation."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-length",
        type=int,
        choices=SUPPORTED_LENGTHS,
        required=True,
    )

    args = parser.parse_args()

    github_run = os.environ["GITHUB_RUN_ID"]
    github_attempt = os.environ["GITHUB_RUN_ATTEMPT"]

    run_id = (
        f"context-{args.max_length}-"
        f"{github_run}-{github_attempt}"
    )

    notebook = json.loads(
        SOURCE.read_text(encoding="utf-8")
    )

    notebook = configure_notebook(
        notebook,
        args.max_length,
    )

    assign_run_id(notebook, run_id)

    metadata = json.loads(
        METADATA.read_text(encoding="utf-8")
    )

    if metadata["id"] != KERNEL_ID:
        raise RuntimeError("Unexpected Kaggle kernel")

    if set(metadata["dataset_sources"]) != EXPECTED_DATASETS:
        raise RuntimeError("Unexpected adapter attachments")

    if metadata["code_file"] != SOURCE.name:
        raise RuntimeError("Unexpected notebook filename")

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    target = RUN_DIR / SOURCE.name

    target.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    (RUN_DIR / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    (RUN_DIR / "experiment.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "max_length": args.max_length,
                "kernel_id": KERNEL_ID,
                "github_run_id": github_run,
                "github_run_attempt": github_attempt,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("Staged notebook:", target)
    print("Experiment:", run_id)
    print("Maximum tokens:", args.max_length)


if __name__ == "__main__":
    main()
