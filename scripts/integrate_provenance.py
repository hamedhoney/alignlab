import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
INTEGRITY = ROOT / "src/alignlab/data/integrity.py"
REVISIONS = ROOT / "configs/dataset-revisions.json"

MARKER = "# ALIGNLAB_DATASET_PROVENANCE_V1"

CONFIGS = {
    "01_qlora_finetuning.ipynb": {
        "dataset": "yahma/alpaca-cleaned",
        "load_marker": ('load_dataset("yahma/alpaca-cleaned", split="train")'),
        "split": "train",
        "selection_marker": "processed = raw.map(to_text",
        "manifest_code": """
dataset_manifests = {
    "training": build_manifest(
        [from_alpaca(row) for row in raw.select(range(train_count))],
        DATASET_PROVENANCE_ID,
        "train",
        DATASET_PROVENANCE_REVISION,
        SEED,
        "sft_training",
    ),
    "validation": build_manifest(
        [
            from_alpaca(row)
            for row in raw.select(range(train_count, len(raw)))
        ],
        DATASET_PROVENANCE_ID,
        "train",
        DATASET_PROVENANCE_REVISION,
        SEED,
        "sft_validation",
    ),
}
""",
        "training": True,
    },
    "03_dpo_training.ipynb": {
        "dataset": "trl-lib/ultrafeedback_binarized",
        "load_marker": 'load_dataset(DATASET_ID, split="train")',
        "split": "train",
        "selection_marker": "processed = train_raw.map(convert",
        "manifest_code": """
dataset_manifests = {
    "training": build_manifest(
        [from_preference(row) for row in train_dataset],
        DATASET_PROVENANCE_ID,
        "train",
        DATASET_PROVENANCE_REVISION,
        SEED,
        "dpo_training",
    ),
    "validation": build_manifest(
        [from_preference(row) for row in eval_dataset],
        DATASET_PROVENANCE_ID,
        "train",
        DATASET_PROVENANCE_REVISION,
        SEED,
        "dpo_validation",
    ),
}
""",
        "training": True,
    },
    "04_three_way_evaluation.ipynb": {
        "dataset": "trl-lib/ultrafeedback_binarized",
        "load_marker": 'load_dataset(DATASET_ID, split="test")',
        "split": "test",
        "selection_marker": "pairs = [parse_pair(row) for row in heldout]",
        "manifest_code": """
dataset_manifests = {
    "evaluation": build_manifest(
        [from_preference(row) for row in pairs],
        DATASET_PROVENANCE_ID,
        "test",
        DATASET_PROVENANCE_REVISION,
        SEED,
        "three_way_evaluation",
    ),
}
""",
        "training": False,
    },
}

SAVE_MANIFESTS = """
manifest_dir = OUTPUT_DIR / "manifests"
manifest_dir.mkdir(parents=True, exist_ok=True)

for manifest_name, manifest in dataset_manifests.items():
    if not verify_manifest(manifest):
        raise RuntimeError("Manifest fingerprint verification failed")

    manifest_path = manifest_dir / f"{manifest_name}.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\\n",
        encoding="utf-8",
    )
    print("Saved manifest:", manifest_path)
    print("Fingerprint:", manifest["manifest_fingerprint"])
"""

TRAINING_AUDIT = """
validation_audit = compare_manifests(
    dataset_manifests["training"],
    dataset_manifests["validation"],
)

(manifest_dir / "validation_audit.json").write_text(
    json.dumps(validation_audit, indent=2) + "\\n",
    encoding="utf-8",
)

if validation_audit["status"] != "clean_exact_match":
    raise RuntimeError(
        "Training/validation contamination detected: "
        + str(validation_audit["status"])
    )
"""

REPORT_PROVENANCE = """
    "dataset_provenance": {
        "dataset_id": DATASET_PROVENANCE_ID,
        "revision": DATASET_PROVENANCE_REVISION,
        "manifests": {
            name: {
                "fingerprint": manifest["manifest_fingerprint"],
                "dataset_fingerprint": manifest["dataset_fingerprint"],
                "num_examples": manifest["num_examples"],
            }
            for name, manifest in dataset_manifests.items()
        },
    },
"""

ADAPTER_PROVENANCE = """
import shutil

adapter_manifest_dir = adapter_dir / "manifests"
shutil.copytree(
    manifest_dir,
    adapter_manifest_dir,
    dirs_exist_ok=True,
)
"""


def make_cell(source: str) -> dict:
    ast.parse(source)

    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one marker: {old}")

    return source.replace(old, new, 1)


def upgrade_notebook(
    filename: str,
    config: dict,
    revision: str,
    integrity_source: str,
) -> dict:
    path = NOTEBOOKS / filename
    notebook = json.loads(path.read_text(encoding="utf-8"))

    if any(MARKER in "".join(cell["source"]) for cell in notebook["cells"]):
        raise RuntimeError(f"Already upgraded: {filename}")

    cells = []
    loads = 0
    selections = 0
    reports = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            cells.append(cell)
            continue

        source = "".join(cell["source"])

        cell["outputs"] = []
        cell["execution_count"] = None

        if config["load_marker"] in source:
            pinned_load = (
                "load_dataset("
                f"{config['dataset']!r}, "
                f"split={config['split']!r}, "
                "revision=DATASET_PROVENANCE_REVISION)"
            )

            source = replace_once(
                source,
                config["load_marker"],
                pinned_load,
            )

            prefix = (
                f"{MARKER}\n"
                f"DATASET_PROVENANCE_ID = {config['dataset']!r}\n"
                f"DATASET_PROVENANCE_REVISION = {revision!r}\n\n"
            )

            cells.append(make_cell(prefix + integrity_source))
            loads += 1

        if "report = {" in source:
            source = replace_once(
                source,
                "report = {",
                "report = {" + REPORT_PROVENANCE,
            )

            if config["training"]:
                source += "\n" + ADAPTER_PROVENANCE

            reports += 1

        cell["source"] = source.splitlines(keepends=True)
        cells.append(cell)

        if config["selection_marker"] in source:
            manifest_source = config["manifest_code"] + SAVE_MANIFESTS

            if config["training"]:
                manifest_source += TRAINING_AUDIT

            cells.append(make_cell(manifest_source))
            selections += 1

    if (loads, selections, reports) != (1, 1, 1):
        raise RuntimeError(
            f"Unexpected notebook structure: {filename}; "
            f"loads={loads}, selections={selections}, "
            f"reports={reports}"
        )

    notebook["cells"] = cells

    return notebook


def main() -> None:
    revisions = json.loads(REVISIONS.read_text(encoding="utf-8"))["datasets"]

    integrity_source = INTEGRITY.read_text(encoding="utf-8")
    ast.parse(integrity_source)

    updated = {}

    for filename, config in CONFIGS.items():
        revision = revisions[config["dataset"]]

        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError(f"Unpinned revision: {revision}")

        updated[filename] = upgrade_notebook(
            filename,
            config,
            revision,
            integrity_source,
        )

    for filename, notebook in updated.items():
        path = NOTEBOOKS / filename

        path.write_text(
            json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        print("Updated:", path)


if __name__ == "__main__":
    main()
