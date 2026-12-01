import ast
import json
import os
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "notebooks/03_dpo_training.ipynb"
RUN_DIR = ROOT / "kaggle/dpo-smoke-run"

KERNEL_ID = "hamedhani/alignlab-dpo-smoke-test"

INITIAL_LOSS_SCALE = 128.0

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
    "fp16": True,
    "bf16": False,
}

REQUIRED_MARKERS = (
    "# ALIGNLAB_DATASET_PROVENANCE_V1",
    "# ALIGNLAB_MODEL_PROVENANCE_V1",
    "# ALIGNLAB_TRAINING_AUDIT_V1",
    "# ALIGNLAB_REFERENCE_AUDIT_V1",
    "# ALIGNLAB_VERIFIED_SFT_RESOLVER_V1",
)

PREFLIGHT = """
verify_trainability(model)

if len(train_dataset) != MAX_TRAIN:
    raise RuntimeError("Unexpected smoke-test training size")

if len(eval_dataset) != MAX_EVAL:
    raise RuntimeError("Unexpected smoke-test validation size")

if trainer.args.max_steps != MAX_STEPS:
    raise RuntimeError("Unexpected smoke-test step count")

# Configure conservative FP16 loss scaling.
scaler = getattr(trainer.accelerator, "scaler", None)

amp_audit = {
    "fp16": bool(trainer.args.fp16),
    "bf16": bool(trainer.args.bf16),
    "scaler_available": scaler is not None,
    "original_scale": None,
    "configured_scale": None,
}

if trainer.args.fp16:
    if scaler is None:
        raise RuntimeError("FP16 gradient scaler is unavailable")

    scaler_state = scaler.state_dict()

    if "scale" not in scaler_state:
        raise RuntimeError("Unexpected gradient scaler state")

    amp_audit["original_scale"] = float(
        scaler_state["scale"]
    )

    scaler_state["scale"] = SMOKE_INITIAL_LOSS_SCALE
    scaler_state["growth_interval"] = 2000
    scaler_state["_growth_tracker"] = 0

    scaler.load_state_dict(scaler_state)

    amp_audit["configured_scale"] = float(
        scaler.get_scale()
    )

    if amp_audit["configured_scale"] != SMOKE_INITIAL_LOSS_SCALE:
        raise RuntimeError("FP16 loss scale configuration failed")

print("AMP configuration:", amp_audit)

# Evaluate the identical policy/reference initialization.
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
    "schema_version": 1,
    "run_id": RUN_ID,
    "initial_loss": initial_loss,
    "expected_loss": expected_loss,
    "absolute_difference": abs(initial_loss - expected_loss),
    "initial_metrics": initial_metrics,
    "training_examples": len(train_dataset),
    "validation_examples": len(eval_dataset),
    "expected_steps": MAX_STEPS,
    "amp": amp_audit,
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

if len(training_audit["gradients"]) != MAX_STEPS:
    raise RuntimeError("Incomplete gradient audit history")

if not update_audit["policy_updated"]:
    raise RuntimeError("Policy adapter did not update")

if not update_audit["reference_unchanged"]:
    raise RuntimeError("Reference adapter changed")

final_scaler = getattr(trainer.accelerator, "scaler", None)

amp_final = {
    "initial_scale": smoke_preflight["amp"]["configured_scale"],
    "final_scale": (
        float(final_scaler.get_scale())
        if final_scaler is not None
        else None
    ),
}

training_audit["smoke_test"] = True
training_audit["run_id"] = RUN_ID
training_audit["smoke_preflight"] = smoke_preflight
training_audit["amp_final"] = amp_final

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
    "amp": amp_final,
    "passed": True,
}

(OUTPUT_DIR / "smoke_result.json").write_text(
    json.dumps(smoke_result, indent=2, allow_nan=False) + "\\n",
    encoding="utf-8",
)

print("DPO smoke test passed:", smoke_result)
"""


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


def clear_cell_outputs(cell: dict) -> None:
    """Remove stale notebook execution state."""
    if cell["cell_type"] == "code":
        cell["outputs"] = []
        cell["execution_count"] = None


def update_cell(cell: dict, source: str) -> None:
    """Update a normal Python cell after syntax validation."""
    ast.parse(source)

    cell["source"] = source.splitlines(keepends=True)

    clear_cell_outputs(cell)


def is_magic_cell(source: str) -> bool:
    """Identify notebook magic or shell-command cells."""
    for line in source.splitlines():
        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            continue

        return stripped.startswith(("%", "!"))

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
    """Configure DPOConfig for a short FP16 smoke test."""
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


def validate_markers(notebook: dict) -> None:
    """Verify required provenance and audit integrations."""
    combined = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )

    for marker in REQUIRED_MARKERS:
        if combined.count(marker) != 1:
            raise RuntimeError(f"Missing or duplicate integration marker: {marker}")


def validate_staged_notebook(notebook: dict) -> None:
    """Validate the final smoke-test notebook."""
    validate_markers(notebook)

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

    required = (
        "SMOKE_INITIAL_LOSS_SCALE =",
        "scaler.load_state_dict(scaler_state)",
        "initial_metrics = trainer.evaluate()",
        "smoke_preflight = {",
        "smoke_result = {",
        'training_audit["smoke_test"] = True',
        "trainer.train()",
    )

    for marker in required:
        if combined.count(marker) != 1:
            raise RuntimeError(f"Invalid smoke-test marker count: {marker}")

    training_position = combined.index("trainer.train()")

    preflight_position = combined.index("initial_metrics = trainer.evaluate()")

    final_position = combined.index("smoke_result = {")

    if preflight_position >= training_position:
        raise RuntimeError("Smoke-test preflight must run before training")

    if final_position <= training_position:
        raise RuntimeError("Final checks must run after training")


def stage_notebook(
    notebook: dict,
    run_id: str,
    initial_loss_scale: float = INITIAL_LOSS_SCALE,
) -> dict:
    """Prepare an isolated smoke-test notebook."""
    if not 1 <= initial_loss_scale <= 65536:
        raise ValueError("Invalid initial FP16 loss scale")

    validate_markers(notebook)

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

        # Preserve IPython magic and shell commands.
        if is_magic_cell(source):
            clear_cell_outputs(cell)
            cells.append(cell)
            continue

        ast.parse(source)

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
            preflight_source = (
                f"SMOKE_INITIAL_LOSS_SCALE = {initial_loss_scale!r}\n\n" + PREFLIGHT.strip() + "\n"
            )

            cells.append(make_cell(preflight_source))

            preflight_count += 1

        if source != original:
            update_cell(cell, source)
        else:
            clear_cell_outputs(cell)

        cells.append(cell)

        if "training_audit = {" in source:
            cells.append(make_cell(FINAL_CHECKS))

            final_count += 1

    if found != set(values):
        missing = sorted(set(values) - found)

        raise RuntimeError(f"Missing notebook configuration: {missing}")

    actual_counts = (
        trainer_count,
        preflight_count,
        final_count,
    )

    if actual_counts != (1, 1, 1):
        raise RuntimeError(f"Unexpected notebook structure: {actual_counts}")

    notebook["cells"] = cells

    normalize_cell_ids(notebook)
    validate_staged_notebook(notebook)

    return notebook


def save_json(path: Path, payload: dict) -> None:
    """Save a structured JSON artifact."""
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """Stage the smoke-test notebook and Kaggle metadata."""
    github_run = os.environ["GITHUB_RUN_ID"]
    github_attempt = os.environ["GITHUB_RUN_ATTEMPT"]

    initial_loss_scale = float(
        os.environ.get(
            "DPO_INITIAL_LOSS_SCALE",
            str(INITIAL_LOSS_SCALE),
        )
    )

    run_id = f"dpo-smoke-{github_run}-{github_attempt}"

    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))

    notebook = stage_notebook(
        notebook,
        run_id,
        initial_loss_scale=initial_loss_scale,
    )

    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = "03_dpo_smoke_test.ipynb"

    notebook_path = RUN_DIR / filename

    notebook_path.write_text(
        json.dumps(
            notebook,
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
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

    save_json(
        RUN_DIR / "kernel-metadata.json",
        metadata,
    )

    experiment = {
        "schema_version": 1,
        "run_id": run_id,
        "kernel_id": KERNEL_ID,
        "configuration": CONFIG,
        "trainer_configuration": TRAINER_CONFIG,
        "amp_configuration": {
            "fp16": True,
            "bf16": False,
            "initial_loss_scale": initial_loss_scale,
            "growth_interval": 2000,
        },
        "git_commit": os.environ.get("GITHUB_SHA"),
    }

    save_json(
        RUN_DIR / "experiment.json",
        experiment,
    )

    print("Staged:", notebook_path)
    print("Experiment:", run_id)
    print("Kernel:", KERNEL_ID)
    print("Training examples:", CONFIG["MAX_TRAIN"])
    print("Validation examples:", CONFIG["MAX_EVAL"])
    print("Optimizer steps:", CONFIG["MAX_STEPS"])
    print("Initial FP16 loss scale:", initial_loss_scale)
    print("Notebook syntax validation passed.")
    print("Provenance integration checks passed.")
    print("Smoke-test staging complete.")


if __name__ == "__main__":
    main()
