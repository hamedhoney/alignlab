"""Stage the five-step GRPO pilot experiment; never submit a GPU job."""

import argparse
import ast
import json
import tempfile
from pathlib import Path

from stage_five_model_evaluation import stage
from stage_grpo_baseline import AUDIT, ROOT, digest
from stage_grpo_baseline_v2 import inline_source, sha256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def build(output, run_id):
    audit = load(ROOT / "results/grpo-provenance/audit.json")
    require(
        audit.pop("audit_fingerprint") == AUDIT and digest(audit) == AUDIT,
        "Audit fingerprint mismatch",
    )
    require(audit["passed"] and not audit["blockers"], "Audit failed")
    selection = audit["profiles"]["pilot"]
    directory = ROOT / "results/grpo-dataset-selection/pilot" / selection
    plan = load(directory / "selection.json")
    require(
        plan.pop("selection_fingerprint") == selection and digest(plan) == selection,
        "Selection mismatch",
    )
    inventory = load(directory / "artifact_inventory.json")
    for name, expected in inventory.items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Unsafe path")
        require(sha256(directory / name) == expected, "Dataset inventory mismatch")
    records = load(directory / "training.json")
    validation = load(directory / "validation.json")
    vm = load(directory / "manifests/validation.json")
    expected = plan["manifests"]["validation"]
    require(
        vm.pop("manifest_fingerprint") == expected and digest(vm) == expected,
        "Validation manifest mismatch",
    )
    require(
        digest(validation) == vm["content_fingerprint"] and len(validation) == 64,
        "Validation content mismatch",
    )
    manifest = load(directory / "manifests/training.json")
    expected = plan["manifests"]["training"]
    require(
        manifest.pop("manifest_fingerprint") == expected and digest(manifest) == expected,
        "Training manifest mismatch",
    )
    require(digest(records) == manifest["content_fingerprint"], "Training content mismatch")
    cfg = load(ROOT / "configs/grpo-profiles.json")["profiles"]["pilot"]
    require(
        len(records) == cfg["training_examples"] == 256 and cfg["max_steps"] == 50,
        "Pilot budget mismatch",
    )
    require(cfg["num_generations"] == 4, "Group size mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp), run_id)
        notebook = load(Path(tmp) / "five_model_evaluation.ipynb")
        metadata = load(Path(tmp) / "kernel-metadata.json")
    cells = notebook["cells"]

    def code(i):
        return "".join(cells[i]["source"])

    models = ast.literal_eval(code(4).split("=", 1)[1].strip())
    mount = code(7)
    mount = mount[: mount.index("    audit[name] = {}")] + '\nprint("Parent verified")\n'
    base = code(8).split("model = PeftModel.from_pretrained")[0]
    reward_dir = ROOT / "src/alignlab/rewards"
    files = [reward_dir / n for n in ("answer_parser.py", "math_rewards.py", "math_rewards_v2.py")]
    reward_inventory = {
        str(p.relative_to(ROOT)): sha256(p) for p in [*files, ROOT / "configs/grpo-rewards-v2.json"]
    }
    codes = [code(i) for i in (0, 1, 2)]
    codes += [
        code(3).replace("alignlab-five-model", "alignlab-grpo-pilot"),
        "MODELS = " + repr({"sft-research": models["sft-research"]}),
        code(5),
        mount,
        'MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"',
        base,
        code(9).split("adapter_integrity =")[0],
    ]
    codes += [inline_source(p) for p in files]
    codes += [
        (
            f"TRAIN = {records!r}\n"
            f"VALIDATION = {validation!r}\n"
            f"CFG = {cfg!r}\n"
            f"SELECTION = {selection!r}\n"
            f"AUDIT_FINGERPRINT = {AUDIT!r}\n"
            f"REWARD_INVENTORY = {reward_inventory!r}"
        ),
        (ROOT / "scripts/grpo_pilot_runtime.txt").read_text(),
    ]
    notebook["cells"] = []
    for i, source in enumerate(codes):
        if not source.startswith("%"):
            compile(source, f"cell-{i}", "exec")
        notebook["cells"].append(
            dict(
                id=f"grpo-{i}",
                cell_type="code",
                execution_count=None,
                metadata={},
                outputs=[],
                source=source.splitlines(True),
            )
        )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "grpo_pilot.ipynb"
    path.write_text(json.dumps(notebook, indent=1) + "\n")
    metadata.update(
        id="hamedhani/alignlab-grpo-pilot",
        title="AlignLab GRPO Pilot",
        code_file=path.name,
        dataset_sources=["hamedhani/alignlab-sft-research-adapter"],
    )
    meta = output / "kernel-metadata.json"
    meta.write_text(json.dumps(metadata, indent=2) + "\n")
    report = dict(
        run_id=run_id,
        kernel_id=metadata["id"],
        selection_fingerprint=selection,
        audit_fingerprint=AUDIT,
        configuration=cfg,
        reward_inventory=reward_inventory,
        reward_id="math-correctness-v2",
        notebook_sha256=sha256(path),
        metadata_sha256=sha256(meta),
        gpu_submitted=False,
        passed=True,
    )
    (output / "stage_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    build(args.output, args.run_id)
