import argparse
import ast
import hashlib
import json
import os
import re
from copy import deepcopy
from pathlib import Path

from integrate_adapter_resolver import (
    MARKER,
    RUNTIME_CODE,
    render_json_assignment,
    render_module,
)
from stage_dpo_smoke_test import (
    is_magic_cell,
    make_cell,
    normalize_cell_ids,
    replace_assignments,
    validate_markers,
)

from alignlab.evaluation.dpo_sweep import DPOSweep, canonical_hash
from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "notebooks/03_dpo_training.ipynb"
REGISTRY = ROOT / "configs/model-registry.json"
SWEEP = ROOT / "configs/dpo-sweep.json"
RESOLVER = ROOT / "src/alignlab/adapter_resolver.py"

RUN_DIR = ROOT / "kaggle/dpo-experiment-run"

EXPERIMENT_MARKER = "# ALIGNLAB_DPO_EXPERIMENT_V1"

PARENT_KEYS = (
    "experiment_id",
    "method",
    "adapter_fingerprint",
    "manifest_fingerprint",
    "base_model",
)

SOURCE_RESOLVER = """
def resolve_sft_adapter():
    kaggle_input = Path("/kaggle/input")

    if not kaggle_input.is_dir():
        raise RuntimeError("This experiment requires Kaggle")

    slug = EXPECTED_KAGGLE_DATASET.split("/")[-1]

    candidates = sorted(
        {
            path.parent
            for path in kaggle_input.rglob("adapter_config.json")
            if slug in path.relative_to(kaggle_input).parts
            and (path.parent / "adapter_model.safetensors").is_file()
            and (path.parent / "experiment_manifest.json").is_file()
        }
    )

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one SFT adapter, found {candidates}"
        )

    return str(candidates[0]), None
"""

PREFLIGHT = """
verify_trainability(model)

if len(train_dataset) != MAX_TRAIN:
    raise RuntimeError("Unexpected DPO training dataset size")

if len(eval_dataset) != MAX_EVAL:
    raise RuntimeError("Unexpected DPO validation dataset size")

if trainer.args.max_steps != MAX_STEPS:
    raise RuntimeError("Unexpected DPO optimizer step count")

if trainer.args.learning_rate != DPO_TRIAL_CONFIG["learning_rate"]:
    raise RuntimeError("DPO learning rate mismatch")

if trainer.args.beta != DPO_TRIAL_CONFIG["beta"]:
    raise RuntimeError("DPO beta mismatch")

if parent_resolution.get("passed") is not True:
    raise RuntimeError("SFT parent verification failed")

scaler = getattr(trainer.accelerator, "scaler", None)

if scaler is None:
    raise RuntimeError("FP16 gradient scaler unavailable")

scaler_state = scaler.state_dict()

original_scale = float(scaler_state["scale"])

scaler_state["scale"] = DPO_TRIAL_CONFIG["initial_loss_scale"]
scaler_state["growth_interval"] = 2000
scaler_state["_growth_tracker"] = 0

scaler.load_state_dict(scaler_state)

configured_scale = float(scaler.get_scale())

if configured_scale != DPO_TRIAL_CONFIG["initial_loss_scale"]:
    raise RuntimeError("FP16 loss scale configuration failed")

initial_metrics = trainer.evaluate()

initial_loss = float(initial_metrics["eval_loss"])

if not __import__("math").isfinite(initial_loss):
    raise RuntimeError("Nonfinite initial DPO loss")

if abs(initial_loss - __import__("math").log(2)) > 0.05:
    raise RuntimeError("Unexpected initial DPO loss")

dpo_preflight = {
    "schema_version": 1,
    "run_id": RUN_ID,
    "trial_id": DPO_TRIAL_ID,
    "configuration": DPO_TRIAL_CONFIG,
    "parent": EXPECTED_SFT_PARENT,
    "experiment_fingerprint": DPO_EXPERIMENT_FINGERPRINT,
    "training_examples": len(train_dataset),
    "validation_examples": len(eval_dataset),
    "initial_metrics": initial_metrics,
    "initial_loss": initial_loss,
    "original_loss_scale": original_scale,
    "configured_loss_scale": configured_scale,
    "dataset_manifests": {
        name: {
            "manifest_fingerprint": manifest["manifest_fingerprint"],
            "dataset_fingerprint": manifest["dataset_fingerprint"],
            "num_examples": manifest["num_examples"],
        }
        for name, manifest in dataset_manifests.items()
    },
    "passed": True,
}

(OUTPUT_DIR / "dpo_preflight.json").write_text(
    json.dumps(dpo_preflight, indent=2, allow_nan=False) + "\\n",
    encoding="utf-8",
)

print("DPO experiment preflight:", dpo_preflight)
"""

FINAL_CHECKS = """
if trainer.state.global_step != MAX_STEPS:
    raise RuntimeError("DPO experiment did not complete")

if training_audit.get("passed") is not True:
    raise RuntimeError("DPO training audit failed")

if len(training_audit["gradients"]) != MAX_STEPS:
    raise RuntimeError("Incomplete gradient audit")

if not update_audit["policy_updated"]:
    raise RuntimeError("Policy adapter did not update")

if not update_audit["reference_unchanged"]:
    raise RuntimeError("Reference adapter changed")

dpo_final_metrics = trainer.evaluate()

for entry in trainer.state.log_history:
    for key in ("loss", "eval_loss", "grad_norm"):
        if key in entry and not __import__("math").isfinite(
            float(entry[key])
        ):
            raise RuntimeError(f"Nonfinite DPO metric: {key}")

final_scaler = getattr(trainer.accelerator, "scaler", None)

dpo_experiment_report = {
    "schema_version": 1,
    "experiment_type": "dpo_hyperparameter_trial",
    "run_id": RUN_ID,
    "trial_id": DPO_TRIAL_ID,
    "configuration": DPO_TRIAL_CONFIG,
    "experiment_fingerprint": DPO_EXPERIMENT_FINGERPRINT,
    "parent": EXPECTED_SFT_PARENT,
    "preflight": dpo_preflight,
    "global_step": trainer.state.global_step,
    "expected_steps": MAX_STEPS,
    "final_validation_metrics": dpo_final_metrics,
    "training_history": trainer.state.log_history,
    "final_loss_scale": (
        float(final_scaler.get_scale())
        if final_scaler is not None
        else None
    ),
    "policy_updated": update_audit["policy_updated"],
    "reference_unchanged": update_audit["reference_unchanged"],
    "training_audit_passed": training_audit["passed"],
    "passed": True,
}

(OUTPUT_DIR / "dpo_experiment_report.json").write_text(
    json.dumps(
        dpo_experiment_report,
        indent=2,
        allow_nan=False,
    ) + "\\n",
    encoding="utf-8",
)

print("DPO experiment completed:", RUN_ID)
"""


def load_json(path):
    """Load a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, payload):
    """Write a JSON artifact."""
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


def sha256_file(path):
    """Calculate a file fingerprint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_distribution(registry, parent_id):
    """Load the exact verified parent and distribution inventory."""
    model = registry.get(parent_id)
    config = registry.export_sft_config(parent_id)

    if model.get("distribution_verified") is not True:
        raise ValueError("Parent distribution is not verified")

    report_path = model.get("distribution_report")

    if not report_path:
        if parent_id != "sft-smoke":
            raise ValueError("Missing parent distribution report")

        pointer = load_json(ROOT / "results/adapter-distribution/latest-sft.json")

        report_path = pointer["report_path"]

    path = (ROOT / report_path).resolve()

    if not path.is_relative_to((ROOT / "results").resolve()):
        raise ValueError("Unsafe distribution report path")

    report = load_json(path)

    if report.get("passed") is not True:
        raise ValueError("Distribution verification failed")

    if report.get("published") is not True:
        raise ValueError("Parent adapter was not published")

    if report.get("dry_run") is not False:
        raise ValueError("Parent distribution is a dry run")

    if report.get("status") != "verified_distribution":
        raise ValueError("Unexpected distribution status")

    for report_key, config_key in (
        ("source_repository", "repository"),
        ("source_revision", "revision"),
        ("destination_dataset", "kaggle_dataset"),
    ):
        if report[report_key] != config[config_key]:
            raise ValueError(f"Distribution mismatch: {report_key}")

    source = report["source_verification"]
    destination = report["destination_verification"]

    if source != destination:
        raise ValueError("Distribution verification mismatch")

    if destination.get("passed") is not True:
        raise ValueError("Destination verification failed")

    for key in PARENT_KEYS:
        if destination[key] != config[key]:
            raise ValueError(f"Parent identity mismatch: {key}")

    inventory = report["file_inventory"]

    if not inventory or len(inventory) != report["file_count"]:
        raise ValueError("Invalid distribution inventory")

    for digest in inventory.values():
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("Invalid inventory fingerprint")

    return config, inventory


def replace_source_resolver(source):
    """Replace the hardcoded Kaggle SFT source resolver."""
    tree = ast.parse(source)

    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_sft_adapter"
    ]

    if len(matches) != 1:
        raise RuntimeError("Expected one SFT source resolver")

    node = matches[0]

    lines = source.splitlines(keepends=True)

    lines[node.lineno - 1 : node.end_lineno] = [SOURCE_RESOLVER.strip() + "\n"]

    updated = "".join(lines)

    ast.parse(updated)

    return updated


def configure_trainer(source, config):
    """Apply the selected DPO trial hyperparameters."""
    tree = ast.parse(source)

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
            raise RuntimeError("Expanded DPOConfig arguments unsupported")

        keywords[keyword.arg] = ast.unparse(keyword.value)

    overrides = {
        "learning_rate": config["learning_rate"],
        "beta": config["beta"],
        "max_steps": config["max_steps"],
        "gradient_accumulation_steps": config["gradient_accumulation_steps"],
        "per_device_train_batch_size": config["per_device_train_batch_size"],
        "per_device_eval_batch_size": config["per_device_eval_batch_size"],
        "max_grad_norm": config["max_grad_norm"],
        "warmup_ratio": config["warmup_ratio"],
        "logging_steps": config["logging_steps"],
        "eval_strategy": "steps",
        "eval_steps": config["eval_steps"],
        "save_strategy": "steps",
        "save_steps": config["save_steps"],
        "save_total_limit": 2,
        "load_best_model_at_end": False,
        "logging_nan_inf_filter": False,
        "dataloader_drop_last": False,
        "loss_type": "sigmoid",
        "label_smoothing": 0.0,
        "fp16": True,
        "bf16": False,
        "seed": config["seed"],
        "data_seed": config["seed"],
    }

    for name, value in overrides.items():
        keywords[name] = repr(value)

    replacement = (
        "DPOConfig(\n" + "".join(f"    {name}={value},\n" for name, value in keywords.items()) + ")"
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


def render_experiment(
    trial_id,
    config,
    parent,
    fingerprint,
):
    """Embed the experiment configuration."""
    return (
        EXPERIMENT_MARKER
        + "\n"
        + f"DPO_TRIAL_ID = {trial_id!r}\n"
        + f"DPO_EXPERIMENT_FINGERPRINT = {fingerprint!r}\n"
        + f"EXPECTED_KAGGLE_DATASET = {parent['kaggle_dataset']!r}\n"
        + render_json_assignment("DPO_TRIAL_CONFIG", config)
    )


def render_parent_resolver(parent, inventory, resolver_source):
    """Embed exact parent verification."""
    return (
        MARKER
        + "\n\n"
        + render_module(resolver_source)
        + "\n"
        + render_json_assignment("EXPECTED_SFT_PARENT", parent)
        + "\n"
        + render_json_assignment("EXPECTED_SFT_INVENTORY", inventory)
        + "\n"
        + RUNTIME_CODE.strip()
        + "\n"
    )


def validate_staged_notebook(notebook):
    """Verify generated notebook syntax and execution ordering."""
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
        EXPERIMENT_MARKER,
        MARKER,
        "dpo_preflight = {",
        "dpo_experiment_report = {",
        "trainer.train()",
    )

    for marker in required:
        if combined.count(marker) != 1:
            raise RuntimeError(f"Invalid staged experiment marker: {marker}")

    positions = [
        combined.index(EXPERIMENT_MARKER),
        combined.index(MARKER),
        combined.index("dpo_preflight = {"),
        combined.index("trainer.train()"),
        combined.index("dpo_experiment_report = {"),
    ]

    if positions != sorted(positions):
        raise RuntimeError("Invalid experiment execution ordering")

    if "PeftModel.from_pretrained(" in combined:
        if combined.index(MARKER) >= combined.index("PeftModel.from_pretrained("):
            raise RuntimeError("Parent verification occurs too late")


def stage_notebook(
    notebook,
    trial_id,
    config,
    parent,
    inventory,
    resolver_source,
    run_id,
):
    """Stage a trial without modifying the source notebook."""
    notebook = deepcopy(notebook)

    validate_markers(notebook)

    fingerprint = canonical_hash(
        {
            "configuration": config,
            "parent": parent,
            "inventory": inventory,
        }
    )

    values = {
        "MAX_TRAIN": config["training_examples"],
        "MAX_EVAL": config["validation_examples"],
        "MAX_STEPS": config["max_steps"],
        "MAX_LENGTH": config["max_length"],
        "MAX_PROMPT_LENGTH": config["max_prompt_length"],
        "SEED": config["seed"],
        "RUN_ID": run_id,
        "SFT_REPO": parent["repository"],
    }

    required_assignments = set(values) - {"SFT_REPO"}

    found = set()
    cells = []

    counts = {
        "source_resolver": 0,
        "verified_resolver": 0,
        "trainer": 0,
        "training": 0,
        "final": 0,
    }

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

        if MARKER in source:
            cells.append(
                make_cell(
                    render_parent_resolver(
                        parent,
                        inventory,
                        resolver_source,
                    )
                )
            )

            counts["verified_resolver"] += 1
            continue

        ast.parse(source)

        source, matches = replace_assignments(
            source,
            values,
        )

        if found.intersection(matches):
            raise RuntimeError("Duplicate trial assignment")

        found.update(matches)

        if "def resolve_sft_adapter(" in source:
            cells.append(
                make_cell(
                    render_experiment(
                        trial_id,
                        config,
                        parent,
                        fingerprint,
                    )
                )
            )

            source = replace_source_resolver(source)
            counts["source_resolver"] += 1

        if "DPOConfig(" in source:
            source = configure_trainer(source, config)
            counts["trainer"] += 1

        if "trainer.train()" in source:
            cells.append(make_cell(PREFLIGHT))
            counts["training"] += 1

        ast.parse(source)

        cell["source"] = source.splitlines(keepends=True)
        cells.append(cell)

        if "training_audit = {" in source:
            cells.append(make_cell(FINAL_CHECKS))
            counts["final"] += 1

    if not required_assignments.issubset(found):
        missing = sorted(required_assignments - found)
        raise RuntimeError(f"Missing trial assignments: {missing}")

    if any(count != 1 for count in counts.values()):
        raise RuntimeError(f"Unexpected notebook structure: {counts}")

    notebook["cells"] = cells

    normalize_cell_ids(notebook)
    validate_staged_notebook(notebook)

    return notebook, fingerprint


def main():
    """Stage a registry-aware DPO experiment."""
    parser = argparse.ArgumentParser()

    parser.add_argument("--parent", required=True)
    parser.add_argument("--trial", required=True)

    args = parser.parse_args()

    registry = ModelRegistry.load(REGISTRY)
    sweep = DPOSweep.load(SWEEP)

    sweep.resolve_parent(registry, args.parent)

    config = sweep.get_trial(args.trial)

    parent, inventory = resolve_distribution(
        registry,
        args.parent,
    )

    run = os.environ.get("GITHUB_RUN_ID", "local")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")

    if not re.fullmatch(r"[a-zA-Z0-9-]+", run):
        raise ValueError("Invalid run ID")

    if not attempt.isdigit():
        raise ValueError("Invalid run attempt")

    run_id = f"dpo-{args.parent}-{args.trial}-{run}-{attempt}"

    notebook, fingerprint = stage_notebook(
        notebook=load_json(SOURCE),
        trial_id=args.trial,
        config=config,
        parent=parent,
        inventory=inventory,
        resolver_source=RESOLVER.read_text(encoding="utf-8"),
        run_id=run_id,
    )

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    filename = "03_dpo_experiment.ipynb"

    notebook_path = RUN_DIR / filename

    save_json(notebook_path, notebook)

    kernel_id = f"hamedhani/alignlab-dpo-{args.parent}-{args.trial}"

    metadata = {
        "id": kernel_id,
        "title": f"AlignLab DPO {args.parent} {args.trial}",
        "code_file": filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [parent["kaggle_dataset"]],
        "competition_sources": [],
        "kernel_sources": [],
    }

    save_json(
        RUN_DIR / "kernel-metadata.json",
        metadata,
    )

    experiment = {
        "schema_version": 1,
        "experiment_type": "dpo_hyperparameter_trial",
        "run_id": run_id,
        "trial_id": args.trial,
        "parent_id": args.parent,
        "parent": parent,
        "configuration": config,
        "experiment_fingerprint": fingerprint,
        "parent_file_inventory": inventory,
        "kernel_id": kernel_id,
        "git_commit": os.environ.get("GITHUB_SHA"),
        "source_notebook_sha256": sha256_file(SOURCE),
        "staged_notebook_sha256": sha256_file(notebook_path),
        "gpu_submitted": False,
    }

    save_json(
        RUN_DIR / "experiment.json",
        experiment,
    )

    print("Staged:", notebook_path)
    print("Trial:", args.trial)
    print("Parent:", args.parent)
    print("Parent experiment:", parent["experiment_id"])
    print("Verified parent files:", len(inventory))
    print("Learning rate:", config["learning_rate"])
    print("Beta:", config["beta"])
    print("Optimizer steps:", config["max_steps"])
    print("Experiment fingerprint:", fingerprint)
    print("Notebook staging passed.")
    print("No GPU training submitted.")


if __name__ == "__main__":
    main()
