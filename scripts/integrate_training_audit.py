import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK = ROOT / "notebooks/03_dpo_training.ipynb"
AUDIT_MODULE = ROOT / "src/alignlab/training_audit.py"

MARKER = "# ALIGNLAB_TRAINING_AUDIT_V1"

INITIAL_CHECKS = """
initialization_audit = verify_initialization(model)
trainability_audit = verify_trainability(model)

initial_policy = snapshot_adapter(model, "dpo")
initial_reference = snapshot_adapter(model, "reference")

print("Initialization audit:", initialization_audit)
print("Trainability audit:", trainability_audit)
"""

CALLBACK_CODE = """
from transformers import TrainerCallback


class TrainingAuditCallback(TrainerCallback):
    def __init__(self):
        self.optimizer_audit = None
        self.gradient_history = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.optimizer_audit = verify_optimizer(
            kwargs["model"],
            kwargs["optimizer"],
        )
        print("Optimizer audit:", self.optimizer_audit)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        statistics = gradient_statistics(kwargs["model"])

        statistics["step"] = state.global_step + 1

        self.gradient_history.append(statistics)

        if not statistics["passed"]:
            raise RuntimeError(
                "Gradient audit failed: " + str(statistics)
            )


training_audit_callback = TrainingAuditCallback()
trainer.add_callback(training_audit_callback)
"""

FINAL_CHECKS = """
update_audit = verify_training_updates(
    model,
    initial_policy,
    initial_reference,
)

if not training_audit_callback.gradient_history:
    raise RuntimeError("No optimizer-step gradients were recorded")

if training_audit_callback.optimizer_audit is None:
    raise RuntimeError("Optimizer audit was not executed")

training_audit = {
    "schema_version": 1,
    "initialization": initialization_audit,
    "trainability": trainability_audit,
    "optimizer": training_audit_callback.optimizer_audit,
    "gradients": training_audit_callback.gradient_history,
    "updates": update_audit,
    "global_step": trainer.state.global_step,
    "training_history": trainer.state.log_history,
    "passed": True,
}

training_audit_path = OUTPUT_DIR / "training_audit.json"

training_audit_path.write_text(
    json.dumps(training_audit, indent=2, allow_nan=False) + "\\n",
    encoding="utf-8",
)

print("Training audit:", training_audit_path)
print("Policy updated:", update_audit["policy_updated"])
print("Reference unchanged:", update_audit["reference_unchanged"])
"""

SAVE_AUDIT = """
(adapter_dir / "training_audit.json").write_text(
    json.dumps(training_audit, indent=2, allow_nan=False) + "\\n",
    encoding="utf-8",
)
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
    """Update notebook code and clear stale outputs."""
    ast.parse(source)

    cell["source"] = source.splitlines(keepends=True)
    cell["outputs"] = []
    cell["execution_count"] = None


def integrate(notebook: dict, module_source: str) -> dict:
    """Insert training diagnostics into the DPO notebook."""
    combined = "\n".join("".join(cell["source"]) for cell in notebook["cells"])

    if MARKER in combined:
        print("Training audit already integrated.")
        return notebook

    cells = []

    initialization_count = 0
    callback_count = 0
    final_count = 0
    save_count = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            cells.append(cell)
            continue

        source = "".join(cell["source"])
        original = source

        if "trainer = DPOTrainer(" in source:
            tree = ast.parse(source)
            lines = source.splitlines(keepends=True)

            training_nodes = []

            for node in tree.body:
                if not isinstance(node, ast.Assign):
                    continue

                value = node.value

                if not isinstance(value, ast.Call):
                    continue

                if not isinstance(value.func, ast.Attribute):
                    continue

                if value.func.attr != "train":
                    continue

                if not isinstance(value.func.value, ast.Name):
                    continue

                if value.func.value.id == "trainer":
                    training_nodes.append(node)

            if len(training_nodes) != 1:
                raise RuntimeError("Expected exactly one trainer.train() call")

            node = training_nodes[0]

            before = "".join(lines[: node.lineno - 1])
            after = "".join(lines[node.lineno - 1 :])

            cells.append(
                make_cell(
                    "from transformers import TrainerCallback\n\n"
                    + module_source.rstrip()
                    + "\n"
                    + MARKER
                    + "\n"
                    + INITIAL_CHECKS
                )
            )

            initialization_count += 1

            callback = CALLBACK_CODE.replace(
                "from transformers import TrainerCallback\n",
                "",
                1,
            )

            cells.append(make_cell(before))
            cells.append(make_cell(callback))

            callback_count += 1

            cells.append(make_cell(after))
            cells.append(make_cell(FINAL_CHECKS))

            final_count += 1

            continue

        if "adapter_manifest_dir" in source:
            source += "\n" + SAVE_AUDIT
            save_count += 1

        if source != original:
            update_cell(cell, source)

        cells.append(cell)

    actual = (
        initialization_count,
        callback_count,
        final_count,
        save_count,
    )

    if actual != (1, 1, 1, 1):
        raise RuntimeError(f"Unexpected notebook structure: {actual}")

    notebook["cells"] = cells

    return notebook


def main() -> None:
    """Apply training audit integration."""
    module_source = AUDIT_MODULE.read_text(encoding="utf-8")

    tree = ast.parse(module_source)

    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        lines = module_source.splitlines(keepends=True)

        module_source = "".join(lines[tree.body[0].end_lineno :]).lstrip()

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
    print("DPO training audit integration complete.")


if __name__ == "__main__":
    main()
