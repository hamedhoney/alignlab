"""Stage generation-only reasoning evaluation from verified artifacts."""

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

from stage_five_model_evaluation import ROOT, load, stage

KERNEL = "hamedhani/alignlab-grpo-baseline"
AUDIT = "b4d34e877b5fbd5e6d7050f449900a54afcaa669a5cc7a61725fde846ebb0680"


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def build(output, run_id):
    audit = load(ROOT / "results/grpo-provenance/audit.json")
    if audit.pop("audit_fingerprint") != AUDIT or digest(audit) != AUDIT or not audit["passed"]:
        raise ValueError("Audit identity mismatch")
    selection = audit["profiles"]["research"]
    directory = ROOT / "results/grpo-dataset-selection/research" / selection
    inventory = load(directory / "artifact_inventory.json")
    for name, expected in inventory.items():
        path = directory / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Inventory mismatch: {name}")
    plan = load(directory / "selection.json")
    if plan.pop("selection_fingerprint") != selection or digest(plan) != selection:
        raise ValueError("Selection mismatch")
    records = load(directory / "validation.json")
    manifest = load(directory / "manifests/validation.json")
    if (
        manifest.pop("manifest_fingerprint") != plan["manifests"]["validation"]
        or digest(manifest) != plan["manifests"]["validation"]
        or digest(records) != manifest["content_fingerprint"]
        or len(records) != 200
    ):
        raise ValueError("Validation identity mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp), run_id)
        notebook = load(Path(tmp) / "five_model_evaluation.ipynb")
        metadata = load(Path(tmp) / "kernel-metadata.json")
    cells = notebook["cells"]
    mount = "".join(cells[7]["source"])
    mount = (
        mount[: mount.index("    audit[name] = {}")]
        + mount[mount.index("    if name != 'sft-research':") :]
    )
    mount = mount.replace("All mounted adapter and benchmark checks passed.", "Adapters verified.")
    parser = (ROOT / "src/alignlab/rewards/answer_parser.py").read_text()
    setup = "".join(cells[3]["source"]).replace("alignlab-five-model", "alignlab-grpo-baseline")
    codes = ["".join(cells[i]["source"]) for i in (0, 1, 2)]
    codes += [
        setup,
        "".join(cells[4]["source"]),
        "".join(cells[5]["source"]),
        mount,
        'MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"',
        "".join(cells[8]["source"]),
        "".join(cells[9]["source"]),
        parser,
        "RECORDS = " + repr(records),
        "SELECTION = " + repr(selection),
        "AUDIT_FINGERPRINT = " + repr(AUDIT),
        (ROOT / "scripts/grpo_baseline_runtime.txt").read_text(),
    ]
    notebook["cells"] = []
    for i, code in enumerate(codes):
        if not code.startswith("%"):
            compile(code, f"cell-{i}", "exec")
        notebook["cells"].append(
            dict(
                id=f"baseline-{i}",
                cell_type="code",
                execution_count=None,
                metadata={},
                outputs=[],
                source=code.splitlines(True),
            )
        )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "grpo_baseline.ipynb"
    path.write_text(json.dumps(notebook, indent=1) + "\n")
    metadata.update(id=KERNEL, title="AlignLab GRPO Baseline", code_file=path.name)
    meta = output / "kernel-metadata.json"
    meta.write_text(json.dumps(metadata, indent=2) + "\n")
    report = dict(
        run_id=run_id,
        kernel_id=KERNEL,
        selection_fingerprint=selection,
        audit_fingerprint=AUDIT,
        notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        metadata_sha256=hashlib.sha256(meta.read_bytes()).hexdigest(),
        gpu_submitted=False,
        passed=True,
    )
    (output / "stage_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--run-id", required=True)
    args = cli.parse_args()
    if not re.fullmatch(r"\d+-\d+", args.run_id):
        raise ValueError("Invalid run ID")
    build(args.output, args.run_id)
