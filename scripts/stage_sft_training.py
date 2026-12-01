import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "notebooks/01_qlora_finetuning.ipynb"
CONFIG = ROOT / "configs/sft-training-profiles.json"
RUN_DIR = ROOT / "kaggle/sft-profile-run"

REQUIRED_MARKERS = (
    "# ALIGNLAB_DATASET_PROVENANCE_V1",
    "# ALIGNLAB_MODEL_PROVENANCE_V1",
)

PROFILE_MARKER = "# ALIGNLAB_SFT_PROFILE_V1"

PREFLIGHT = """
if len(train_dataset) != MAX_TRAIN_EXAMPLES:
    raise RuntimeError("Unexpected SFT training dataset size")

if len(eval_dataset) != MAX_EVAL_EXAMPLES:
    raise RuntimeError("Unexpected SFT validation dataset size")

if trainer.args.n_gpu != 1:
    raise RuntimeError("Expected exactly one GPU")

trainable_parameters = [
    parameter
    for parameter in trainer.model.parameters()
    if parameter.requires_grad
]

if not trainable_parameters:
    raise RuntimeError("No trainable SFT parameters")

if any(
    parameter.dtype != torch.float32
    for parameter in trainable_parameters
):
    raise RuntimeError("Expected FP32 trainable adapter parameters")

scaler = getattr(trainer.accelerator, "scaler", None)

if scaler is None:
    raise RuntimeError("FP16 gradient scaler unavailable")

scaler_state = scaler.state_dict()
original_scale = float(scaler_state["scale"])

scaler_state["scale"] = SFT_INITIAL_LOSS_SCALE
scaler_state["growth_interval"] = 2000
scaler_state["_growth_tracker"] = 0

scaler.load_state_dict(scaler_state)

configured_scale = float(scaler.get_scale())

if configured_scale != SFT_INITIAL_LOSS_SCALE:
    raise RuntimeError("SFT loss scale configuration failed")

sft_preflight = {
    "schema_version": 1,
    "run_id": SFT_RUN_ID,
    "profile": SFT_PROFILE,
    "training_examples": len(train_dataset),
    "validation_examples": len(eval_dataset),
    "trainable_parameters": sum(
        parameter.numel()
        for parameter in trainable_parameters
    ),
    "original_loss_scale": original_scale,
    "configured_loss_scale": configured_scale,
    "passed": True,
}

(OUTPUT_DIR / "sft_preflight.json").write_text(
    json.dumps(sft_preflight, indent=2, allow_nan=False) + "\\n",
    encoding="utf-8",
)

print("SFT preflight:", sft_preflight)
"""

FINAL_CHECKS = """
sft_final_metrics = trainer.evaluate()

sft_history = trainer.state.log_history

for entry in sft_history:
    for key in ("loss", "eval_loss", "grad_norm"):
        if key in entry and not __import__("math").isfinite(
            float(entry[key])
        ):
            raise RuntimeError(f"Nonfinite SFT metric: {key}")

sft_final_loss = float(sft_final_metrics["eval_loss"])

if not __import__("math").isfinite(sft_final_loss):
    raise RuntimeError("Nonfinite final SFT validation loss")

if trainer.state.global_step != trainer.state.max_steps:
    raise RuntimeError("SFT training did not complete")

sft_final_scaler = getattr(trainer.accelerator, "scaler", None)

sft_training_report = {
    "schema_version": 1,
    "experiment_type": "profiled_sft_training",
    "run_id": SFT_RUN_ID,
    "profile": SFT_PROFILE,
    "configuration": SFT_PROFILE_CONFIG,
    "preflight": sft_preflight,
    "global_step": trainer.state.global_step,
    "expected_steps": trainer.state.max_steps,
    "final_validation_metrics": sft_final_metrics,
    "training_history": sft_history,
    "final_loss_scale": (
        float(sft_final_scaler.get_scale())
        if sft_final_scaler is not None
        else None
    ),
    "passed": True,
}

(OUTPUT_DIR / "sft_training_report.json").write_text(
    json.dumps(
        sft_training_report,
        indent=2,
        allow_nan=False,
    ) + "\\n",
    encoding="utf-8",
)

print("SFT profile completed:", SFT_PROFILE)
print("Optimizer steps:", trainer.state.global_step)
print("Final validation loss:", sft_final_loss)
"""


def load_json(path: Path) -> dict:
    """Read a JSON configuration."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict) -> None:
    """Save a JSON artifact."""
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def load_profile(name: str, path: Path = CONFIG) -> dict:
    """Load and validate a training profile."""
    data = load_json(path)

    if data.get("schema_version") != 1:
        raise ValueError("Unsupported training profile schema")

    if name not in data["profiles"]:
        raise ValueError(f"Unknown SFT profile: {name}")

    profile = {
        **data["defaults"],
        **data["profiles"][name],
    }

    integer_fields = (
        "training_examples",
        "validation_examples",
        "max_length",
        "lora_r",
        "lora_alpha",
        "gradient_accumulation_steps",
        "num_train_epochs",
        "logging_steps",
        "eval_steps",
        "save_steps",
    )

    for field in integer_fields:
        value = profile[field]

        if type(value) is not int or value <= 0:
            raise ValueError(f"Invalid profile field: {field}")

    if not 0 < profile["learning_rate"] <= 0.01:
        raise ValueError("Invalid learning rate")

    if not 1 <= profile["initial_loss_scale"] <= 65536:
        raise ValueError("Invalid FP16 loss scale")

    if not 0 <= profile["warmup_ratio"] < 1:
        raise ValueError("Invalid warmup ratio")

    if profile["max_grad_norm"] <= 0:
        raise ValueError("Invalid maximum gradient norm")

    if profile["max_length"] < 128:
        raise ValueError("Sequence length is too small")

    if profile["training_examples"] + profile["validation_examples"] > 51760:
        raise ValueError("Profile exceeds source dataset size")

    profile["estimated_steps"] = (
        math.ceil(profile["training_examples"] / profile["gradient_accumulation_steps"])
        * profile["num_train_epochs"]
    )

    return profile


def is_magic_cell(source: str) -> bool:
    """Identify IPython installation and shell-command cells."""
    for line in source.splitlines():
        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            continue

        return stripped.startswith(("%", "!"))

    return False


def make_cell(source: str) -> dict:
    """Create a syntax-validated notebook cell."""
    ast.parse(source)

    return {
        "cell_type": "code",
        "id": uuid4().hex[:8],
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def replace_assignments(
    source: str,
    values: dict,
) -> tuple[str, set[str]]:
    """Replace selected top-level assignments."""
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


def configure_trainer(
    source: str,
    profile: dict,
) -> str:
    """Configure SFTTrainer for the selected profile."""
    tree = ast.parse(source)

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "SFTConfig"
    ]

    if len(calls) != 1:
        raise RuntimeError("Expected exactly one SFTConfig call")

    call = calls[0]

    if call.args:
        raise RuntimeError("Unexpected positional SFTConfig arguments")

    keywords = {}

    for keyword in call.keywords:
        if keyword.arg is None:
            raise RuntimeError("Expanded SFTConfig arguments unsupported")

        keywords[keyword.arg] = ast.unparse(keyword.value)

    overrides = {
        "max_steps": -1,
        "num_train_epochs": profile["num_train_epochs"],
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": (profile["gradient_accumulation_steps"]),
        "learning_rate": profile["learning_rate"],
        "max_grad_norm": profile["max_grad_norm"],
        "warmup_ratio": profile["warmup_ratio"],
        "logging_steps": profile["logging_steps"],
        "eval_strategy": "steps",
        "eval_steps": profile["eval_steps"],
        "save_strategy": "steps",
        "save_steps": profile["save_steps"],
        "save_total_limit": 2,
        "load_best_model_at_end": False,
        "logging_nan_inf_filter": False,
        "fp16": True,
        "bf16": False,
        "packing": False,
        "seed": profile["seed"],
        "data_seed": profile["seed"],
    }

    for name, value in overrides.items():
        keywords[name] = repr(value)

    replacement = (
        "SFTConfig(\n" + "".join(f"    {name}={value},\n" for name, value in keywords.items()) + ")"
    )

    lines = source.splitlines(keepends=True)

    start = call.lineno - 1
    end = call.end_lineno - 1

    prefix = lines[start][: call.col_offset]
    suffix = lines[end][call.end_col_offset :]

    lines[start : end + 1] = [prefix + replacement + suffix]

    updated = "".join(lines)

    ast.parse(updated)

    return updated


def normalize_cell_ids(notebook: dict) -> None:
    """Ensure every notebook cell has a unique ID."""
    used = set()

    for cell in notebook["cells"]:
        cell_id = cell.get("id")

        if not cell_id or cell_id in used:
            cell_id = uuid4().hex[:8]

            while cell_id in used:
                cell_id = uuid4().hex[:8]

            cell["id"] = cell_id

        used.add(cell_id)

    notebook["nbformat_minor"] = max(
        notebook.get("nbformat_minor", 0),
        5,
    )


def render_profile(
    name: str,
    profile: dict,
    run_id: str,
) -> str:
    """Render the selected experiment configuration."""
    lines = [
        PROFILE_MARKER,
        f"SFT_PROFILE = {name!r}",
        f"SFT_RUN_ID = {run_id!r}",
        (f"SFT_INITIAL_LOSS_SCALE = {profile['initial_loss_scale']!r}"),
        "SFT_PROFILE_CONFIG = {",
    ]

    for key, value in sorted(profile.items()):
        lines.append(f"    {key!r}: {value!r},")

    lines.append("}")

    return "\n".join(lines) + "\n"


def stage_notebook(
    notebook: dict,
    name: str,
    profile: dict,
    run_id: str,
) -> dict:
    """Stage a provenance-preserving SFT notebook."""
    combined = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )

    for marker in REQUIRED_MARKERS:
        if combined.count(marker) != 1:
            raise RuntimeError(f"Missing or duplicate provenance marker: {marker}")

    if PROFILE_MARKER in combined:
        raise RuntimeError("Source notebook already staged")

    values = {
        "MAX_TRAIN_EXAMPLES": profile["training_examples"],
        "MAX_EVAL_EXAMPLES": profile["validation_examples"],
        "MAX_STEPS": -1,
        "MAX_LENGTH": profile["max_length"],
        "LEARNING_RATE": profile["learning_rate"],
        "LORA_R": profile["lora_r"],
        "LORA_ALPHA": profile["lora_alpha"],
        "SEED": profile["seed"],
    }

    found = set()
    cells = []

    trainer_count = 0
    training_count = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            cells.append(cell)
            continue

        source = "".join(cell["source"])

        cell["outputs"] = []
        cell["execution_count"] = None

        if is_magic_cell(source):
            cells.append(cell)
            continue

        ast.parse(source)

        source, matches = replace_assignments(
            source,
            values,
        )

        if found.intersection(matches):
            raise RuntimeError("Duplicate profile assignment")

        found.update(matches)

        if "SFTConfig(" in source:
            source = configure_trainer(source, profile)
            trainer_count += 1

        if "trainer.train()" in source:
            if source.count("trainer.train()") != 1:
                raise RuntimeError("Ambiguous training call")

            cells.append(
                make_cell(
                    render_profile(
                        name,
                        profile,
                        run_id,
                    )
                    + "\n"
                    + PREFLIGHT.strip()
                    + "\n"
                )
            )

            cell["source"] = source.splitlines(keepends=True)

            cells.append(cell)
            cells.append(make_cell(FINAL_CHECKS))

            training_count += 1
            continue

        cell["source"] = source.splitlines(keepends=True)

        cells.append(cell)

    if found != set(values):
        missing = sorted(set(values) - found)

        raise RuntimeError(f"Missing SFT configuration variables: {missing}")

    if (trainer_count, training_count) != (1, 1):
        raise RuntimeError(
            f"Unexpected notebook structure: trainer={trainer_count}, training={training_count}"
        )

    notebook["cells"] = cells

    normalize_cell_ids(notebook)

    return notebook


def main() -> None:
    """Stage a selected SFT experiment."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profile",
        choices=("smoke", "pilot", "research", "full"),
        default="pilot",
    )

    args = parser.parse_args()

    profile = load_profile(args.profile)

    github_run = os.environ.get(
        "GITHUB_RUN_ID",
        "local",
    )

    github_attempt = os.environ.get(
        "GITHUB_RUN_ATTEMPT",
        "1",
    )

    run_id = f"sft-{args.profile}-{github_run}-{github_attempt}"

    kernel_id = f"hamedhani/alignlab-sft-{args.profile}"

    source_bytes = SOURCE.read_bytes()
    notebook = json.loads(source_bytes)

    notebook = stage_notebook(
        notebook,
        args.profile,
        profile,
        run_id,
    )

    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = "01_sft_profile_training.ipynb"

    notebook_path = RUN_DIR / filename

    save_json(notebook_path, notebook)

    metadata = {
        "id": kernel_id,
        "title": f"AlignLab SFT {args.profile.title()}",
        "code_file": filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }

    save_json(
        RUN_DIR / "kernel-metadata.json",
        metadata,
    )

    experiment = {
        "schema_version": 1,
        "experiment_type": "profiled_sft_training",
        "run_id": run_id,
        "profile": args.profile,
        "kernel_id": kernel_id,
        "configuration": profile,
        "git_commit": os.environ.get("GITHUB_SHA"),
        "source_notebook_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "staged_notebook_sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
    }

    save_json(
        RUN_DIR / "experiment.json",
        experiment,
    )

    print("Staged:", notebook_path)
    print("Profile:", args.profile)
    print("Experiment:", run_id)
    print("Kernel:", kernel_id)
    print("Training examples:", profile["training_examples"])
    print("Validation examples:", profile["validation_examples"])
    print("Estimated steps:", profile["estimated_steps"])
    print("Initial loss scale:", profile["initial_loss_scale"])
    print("SFT staging complete.")


if __name__ == "__main__":
    main()
