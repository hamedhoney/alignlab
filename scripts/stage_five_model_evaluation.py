"""Stage a five-model evaluation using the existing audited notebook cells."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS = ("sft-research", *(f"dpo-research-seed-{s}" for s in (42, 123, 456)))
KERNEL = "hamedhani/alignlab-five-model-evaluation"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stage(output, run_id):
    registry = load(ROOT / "configs/model-registry.json")["models"]
    models = {}
    for name in IDS:
        entry = registry[name]
        report = load(ROOT / entry["distribution_report"])
        if not (entry["distribution_verified"] and report["passed"] and report["published"]):
            raise ValueError(f"Unverified distribution: {name}")
        if report["source_verification"] != report["destination_verification"]:
            raise ValueError(f"Distribution mismatch: {name}")
        for key in ("experiment_id", "adapter_fingerprint", "manifest_fingerprint"):
            if entry[key] != report["source_verification"][key]:
                raise ValueError(f"Identity mismatch: {name}/{key}")
        if (
            entry["revision"] != report["source_revision"]
            or entry["repository"] != report["source_repository"]
            or entry["kaggle_dataset"] != report["destination_dataset"]
        ):
            raise ValueError(f"Distribution source mismatch: {name}")
        models[name] = {"entry": entry, "inventory": report["file_inventory"]}
    source = load(ROOT / "notebooks/04_three_way_evaluation.ipynb")
    cells = []

    def add(code):
        cells.append(
            dict(
                cell_type="code",
                execution_count=None,
                metadata={},
                outputs=[],
                source=code.splitlines(keepends=True),
            )
        )

    def old(index):
        return "".join(source["cells"][index]["source"])

    for index in (1, 2, 3):
        add(old(index))
    add(
        old(4)
        .replace('RUN_ID = "manual"', f"RUN_ID = {run_id!r}")
        .replace("alignlab-three-way", "alignlab-five-model")
    )
    add("MODELS = " + repr(models))
    add(old(8))
    add(old(9))
    add("""import shutil
import zipfile

paths = {}
lineage = {}
audit = {}
for name, spec in MODELS.items():
    slug = spec['entry']['kaggle_dataset'].split('/')[-1]
    candidates = [p.parent for p in Path('/kaggle/input').rglob('adapter_config.json')
                  if slug in p.parts]
    if len(candidates) != 1:
        raise RuntimeError(f'Expected one mounted adapter: {name}: {candidates}')
    src = candidates[0]
    dst = Path('/tmp/verified-five-model-inputs') / name
    dst.mkdir(parents=True, exist_ok=False)
    for relative, expected in spec['inventory'].items():
        rel = Path(relative)
        if rel.is_absolute() or '..' in rel.parts:
            raise RuntimeError('Unsafe inventory path')
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if (src / rel).is_file():
            shutil.copyfile(src / rel, target)
        elif rel.parts[0] == 'manifests' and (src / 'manifests.zip').is_file():
            with zipfile.ZipFile(src / 'manifests.zip') as archive:
                matches = [m for m in archive.namelist()
                           if m in (relative, rel.name)]
                if len(matches) != 1:
                    raise RuntimeError(f'Missing or ambiguous manifest: {relative}')
                target.write_bytes(archive.read(matches[0]))
        else:
            raise RuntimeError(f'Missing adapter artifact: {relative}')
        if hash_file(target) != expected:
            raise RuntimeError(f'Artifact hash mismatch: {name}/{relative}')
    info = inspect_adapter_provenance(dst)
    manifest = info['manifest']
    entry = spec['entry']
    if (info['fingerprint'] != entry['adapter_fingerprint'] or
            manifest['experiment_id'] != entry['experiment_id'] or
            manifest['manifest_fingerprint'] != entry['manifest_fingerprint']):
        raise RuntimeError(f'Adapter identity mismatch: {name}')
    paths[name] = dst
    audit[name] = {}
    for split in ('training', 'validation'):
        data = json.loads((dst / 'manifests' / f'{split}.json').read_text())
        if not verify_manifest(data):
            raise RuntimeError(f'Invalid dataset manifest: {name}/{split}')
        overlap = {key: len(set(data[key]) & set(EVALUATION_SELECTION[key]))
                   for key in ('prompt_hashes', 'record_hashes')}
        if any(overlap.values()):
            raise RuntimeError(f'Benchmark contamination: {name}/{split}: {overlap}')
        audit[name][split] = overlap
    if name != 'sft-research':
        lineage[name] = verify_lineage(paths['sft-research'], dst)
        if not lineage[name]['passed']:
            raise RuntimeError(f'Invalid lineage: {name}')
print('All mounted adapter and benchmark checks passed.')
""")
    add(
        old(13).split("model = PeftModel.from_pretrained")[0]
        + """model = PeftModel.from_pretrained(
    base, str(paths['sft-research']), adapter_name='sft-research', is_trainable=False
)
for name in list(paths)[1:]:
    model.load_adapter(str(paths[name]), adapter_name=name, is_trainable=False)
model.eval()
"""
    )
    add(
        old(15).split("def adapter_logit_probe")[0]
        + """adapter_integrity = {name: adapter_tensor_fingerprint(model, name) for name in paths}
if len({v['sha256'] for v in adapter_integrity.values()}) != len(paths):
    raise RuntimeError('Duplicate adapter tensors')
"""
    )
    add(old(17))
    add("""results = {}
with model.disable_adapter():
    results['qwen3-base'] = evaluate_active_adapter()
for name in paths:
    model.set_adapter(name)
    results[name] = evaluate_active_adapter()
for name, result in results.items():
    for row, record in zip(result['per_example'], selected_records, strict=True):
        row['record_hash'] = record.record_hash
    print(name, result['preference_accuracy'])
report = dict(schema_version=1, run_id=RUN_ID, benchmark_id=EVALUATION_SELECTION['benchmark_id'],
              selection_fingerprint=EVALUATION_SELECTION['selection_fingerprint'],
              max_length=MAX_LENGTH, models=MODELS, base_revision=MODEL_REVISION,
              contamination_audit=audit, lineage=lineage, adapter_integrity=adapter_integrity,
              results=results, passed=True)
(OUTPUT_DIR / 'five_model_evaluation.json').write_text(
    json.dumps(report, indent=2, allow_nan=False) + '\\n', encoding='utf-8')
""")
    output.mkdir(parents=True, exist_ok=True)
    notebook = {**source, "cells": cells}
    path = output / "five_model_evaluation.ipynb"
    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    metadata = load(ROOT / "kaggle/three-way/kernel-metadata.json")
    metadata.update(
        id=KERNEL,
        title="AlignLab Five Model Evaluation",
        code_file=path.name,
        dataset_sources=[m["entry"]["kaggle_dataset"] for m in models.values()],
    )
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    plan = dict(
        run_id=run_id,
        kernel_id=KERNEL,
        models=list(models),
        notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        gpu_submitted=False,
        passed=True,
    )
    (output / "stage_report.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    stage(args.output, args.run_id)
