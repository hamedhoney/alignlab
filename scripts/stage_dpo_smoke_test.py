import ast
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "notebooks/03_dpo_training.ipynb"
RUN_DIR = ROOT / "kaggle/dpo-smoke-run"

KERNEL_ID = "hamedhani/alignlab-dpo-smoke-test"

CONFIG = {
    "MAX_TRAIN": 128,
    "MAX_EVAL": 32,
    "MAX_STEPS": 20,
    "MAX_LENGTH": 1024,
    "MAX_PROMPT_LENGTH": 512,
}

TRAINER_CONFIG = {
    "learning_rate": 5e-6,
    "beta": 0.1,
    "gradient_accumulation_steps": 4,
    "logging_steps": 1,
    "eval_steps": 5,
    "save_steps": 20,
    "save_total_limit": 1,
    "load_best_model_at_end": False,
    "logging_nan_inf_filter": False,
    "dataloader_drop_last": False,
    "loss_type": "sigmoid",
    "label_smoothing": 0.0,
}

REQUIRED_MARKERS = (
    "# ALIGNLAB_DATASET_PROVENANCE_V1",
    "# ALIGNLAB_MODEL_PROVENANCE_V1",
    "# ALIGNLAB_TRAINING_AUDIT_V1",
    "# ALIGNLAB_REFERENCE_AUDIT_V1",
)

PREFLIGHT = """
verify_trainability(model)

if len(train_dataset) != MAX_TRAIN:
    raise RuntimeError("Unexpected smoke-test training size")

if len(eval_dataset) != MAX_EVAL:
    raise RuntimeError("Unexpected smoke-test validation size")

if trainer.args.max_steps != MAX_STEPS:
    raise RuntimeError("Unexpected smoke-test step count")

initial_metrics = trainer.evaluate()

initial_loss = float(initial_metrics["eval_loss"])
expected_loss = math.log(2)

if not math.isfinite(initial_loss):
    raise RuntimeError("Initial DPO loss is nonfinite")

if abs(initial_loss - expected_loss) > 0.05:
    raise RuntimeError(
        f"Unexpected initial DPO loss: {initial_loss:.6f}; "
        f"expected approximately {expected_loss:.6f}"
    )

verify_trainability(model)

smoke_preflight = {
    "run_id": RUN_ID,
    "initial_loss": initial_loss,
    "expected_loss": expected_loss,
    "absolute_difference": abs(initial_loss - expected_loss),
    "initial_metrics": initial_metrics,
    "training_examples": len(train_dataset),
    "validation_examples": len(eval_dataset),
    "expected_steps": MAX_STEPS,
    "passed": True,
}

(OUTPUT_DIR / "smoke_preflight.json").write_text(
    json.dumps(smoke_preflight, indent=2, allow_nan=False) + "\\n",
    encoding="utf-8",
)

print("Smoke-test preflight:", smoke_preflight)
"""

FINAL_CHECKS = """
if trainer.state.global_step != MAX_STEPS:
    raise RuntimeError("Smoke test did not complete all optimizer steps")

if not training_audit["passed"]:
    raise RuntimeError("Training audit failed")

training_audit["smoke_test"] = True
training_audit["run_id"] = RUN_ID
training_audit["smoke_preflight"] = smoke_preflight

training_audit_path.write_text(
    json.dumps(training_audit, indent=2, allow_nan=False) + "\\n",
    encoding="utf-8",
)

smoke_result = {
    "schema_version": 1,
    "run_id": RUN_ID,
    "experiment_type": "dpo_smoke_test",
    "global_step": trainer.state.global_step,
    "expected_steps": MAX_STEPS,
    "initial_loss": smoke_preflight["initial_loss"],
    "policy_updated": update_audit["policy_updated"],
    "reference_unchanged": update_audit["reference_unchanged"],
    "passed": True,
}

(OUTPUT_DIR / "smoke_result.json").write_text(
    json.dumps(smoke_result, indent=2, allow_nan=False) + "\\n",
    encoding="utf-8",
)

print("DPO smoke test passed:", smoke_result)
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
    """Update a notebook cell and remove stale outputs."""
    ast.parse(source)

    cell["source"] = source.splitlines(keepends=True)
    cell["outputs"] = []
    cell["execution_count"] = None


def replace_assignments(
    source: str,
    values: dict,
) -> tuple[str, set[str]]:
    """Replace selected top-level notebook assignments."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)

    found = set()

    for node in reversed(tree.body):
        if not isinstance(node, ast.Assign):
            continue

        if len(node.targets) != 1:
            continue

        target = node.targets[0]

        if not isinstance(target, ast.Name):
            continue

        if target.id not in values:
            continue

        name = target.id

        if name in found:
            raise RuntimeError(f"Duplicate assignment: {name}")

        lines[node.lineno - 1 : node.end_lineno] = [f"{name} = {values[name]!r}\n"]

        found.add(name)

    updated = "".join(lines)
    ast.parse(updated)

    return updated, found


def configure_trainer(source: str) -> str:
    """Configure DPOConfig for a short smoke test."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "DPOConfig"
    ]

    if len(calls) != 1:
        raise RuntimeError("Expected exactly one DPOConfig call")

    call = calls[0]

    if call.args:
        raise RuntimeError("Unexpected positional DPOConfig arguments")

    keywords = {}

    for keyword in call.keywords:
        if keyword.arg is None:
            raise RuntimeError("Unsupported expanded DPOConfig arguments")

        keywords[keyword.arg] = ast.unparse(keyword.value)

    for name, value in TRAINER_CONFIG.items():
        keywords[name] = repr(value)

    replacement = (
        "DPOConfig(\n" + "".join(f"    {name}={value},\n" for name, value in keywords.items()) + ")"
    )

    start = call.lineno - 1
    end = call.end_lineno - 1

    prefix = lines[start][: call.col_offset]
    suffix = lines[end][call.end_col_offset :]

    lines[start : end + 1] = [prefix + replacement + suffix]

    updated = "".join(lines)
    ast.parse(updated)

    return updated


def stage_notebook(
    notebook: dict,
    run_id: str,
) -> dict:
    """Prepare an isolated smoke-test notebook."""
    combined = "\n".join("".join(cell["source"]) for cell in notebook["cells"])

    for marker in REQUIRED_MARKERS:
        if combined.count(marker) != 1:
            raise RuntimeError(f"Missing or duplicate integration marker: {marker}")

    values = {
        **CONFIG,
        "RUN_ID": run_id,
    }

    found = set()
    trainer_count = 0
    preflight_count = 0
    final_count = 0

    cells = []

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            cells.append(cell)
            continue

        source = "".join(cell["source"])
        original = source

        # Preserve notebook magic and shell-command cells.
        try:
            ast.parse(source)
        except SyntaxError:
            first_line = source.lstrip().splitlines()[0]

            if first_line.startswith(("%", "!")):
                cell["outputs"] = []
                cell["execution_count"] = None
                cells.append(cell)
                continue

            raise

        if any(name in source for name in values):
            source, matches = replace_assignments(
                source,
                values,
            )

            if found.intersection(matches):
                raise RuntimeError("Duplicate smoke-test configuration assignments")

            found.update(matches)

        if "DPOConfig(" in source:
            source = configure_trainer(source)
            trainer_count += 1

        if "trainer.train()" in source:
            cells.append(make_cell(PREFLIGHT))
            preflight_count += 1

        if source != original:
            update_cell(cell, source)
        else:
            cell["outputs"] = []
            cell["execution_count"] = None

        cells.append(cell)

        if "training_audit = {" in source:
            cells.append(make_cell(FINAL_CHECKS))
            final_count += 1

    if found != set(values):
        missing = sorted(set(values) - found)

        raise RuntimeError(f"Missing notebook configuration: {missing}")

    if (trainer_count, preflight_count, final_count) != (1, 1, 1):
        raise RuntimeError(
            f"Unexpected notebook structure: {trainer_count}, {preflight_count}, {final_count}"
        )

    notebook["cells"] = cells

    return notebook


def main() -> None:
    """Stage the smoke-test notebook and Kaggle metadata."""
    github_run = os.environ["GITHUB_RUN_ID"]
    github_attempt = os.environ["GITHUB_RUN_ATTEMPT"]

    run_id = f"dpo-smoke-{github_run}-{github_attempt}"

    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))

    notebook = stage_notebook(notebook, run_id)

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    filename = "03_dpo_smoke_test.ipynb"

    (RUN_DIR / filename).write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    metadata = {
        "id": KERNEL_ID,
        "title": "AlignLab DPO Smoke Test",
        "code_file": filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [
            "hamedhani/alignlab-qlora-adapter",
        ],
        "competition_sources": [],
        "kernel_sources": [],
    }

    (RUN_DIR / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    experiment = {
        "schema_version": 1,
        "run_id": run_id,
        "kernel_id": KERNEL_ID,
        "configuration": CONFIG,
        "trainer_configuration": TRAINER_CONFIG,
        "git_commit": os.environ.get("GITHUB_SHA"),
    }

    (RUN_DIR / "experiment.json").write_text(
        json.dumps(experiment, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Staged:", RUN_DIR / filename)
    print("Experiment:", run_id)
    print("Kernel:", KERNEL_ID)


if __name__ == "__main__":
    main()
