import json
from pathlib import Path

from datasets import load_dataset

from alignlab.data.integrity import (
    DatasetRecord,
    build_manifest,
    compare_manifests,
    fingerprint,
    from_alpaca,
    from_preference,
)
from alignlab.data.selection import (
    select_clean_indices,
    verify_selection,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/dataset-audit"

SEED = 42
EVAL_START = 16
EVAL_COUNT = 500

SFT_DATASET = "yahma/alpaca-cleaned"
DPO_DATASET = "trl-lib/ultrafeedback_binarized"


def save_json(path: Path, payload: dict) -> None:
    """Save a reproducible JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def save_manifest(
    records: list[DatasetRecord],
    dataset_id: str,
    source_split: str,
    revision: str,
    name: str,
) -> dict:
    """Build and save a dataset manifest."""
    manifest = build_manifest(
        records=records,
        dataset_id=dataset_id,
        source_split=source_split,
        revision=revision,
        seed=SEED,
        split_name=name,
    )

    save_json(OUTPUT / f"{name}.json", manifest)

    print(f"{name}: {len(records)} examples")
    print("Fingerprint:", manifest["manifest_fingerprint"])

    return manifest


def parse_evaluation_pair(row: dict) -> DatasetRecord:
    """Use the same preference parsing as the GPU evaluator."""
    chosen = row["chosen"]
    rejected = row["rejected"]

    if not isinstance(chosen, list):
        raise ValueError("Invalid chosen conversation")

    if not isinstance(rejected, list):
        raise ValueError("Invalid rejected conversation")

    prompt = [message for message in chosen if message.get("role") != "assistant"]

    rejected_prompt = [message for message in rejected if message.get("role") != "assistant"]

    if prompt != rejected_prompt:
        raise ValueError("Preference prompt mismatch")

    chosen_reply = next(
        (message["content"] for message in reversed(chosen) if message.get("role") == "assistant"),
        "",
    )

    rejected_reply = next(
        (
            message["content"]
            for message in reversed(rejected)
            if message.get("role") == "assistant"
        ),
        "",
    )

    if not prompt or not chosen_reply or not rejected_reply:
        raise ValueError("Incomplete evaluation pair")

    return DatasetRecord(
        prompt=prompt,
        chosen=chosen_reply,
        rejected=rejected_reply,
    )


def main() -> None:
    """Generate source manifests and a clean evaluation selection."""
    OUTPUT.mkdir(parents=True, exist_ok=True)

    config = ROOT / "configs/dataset-revisions.json"

    revisions = json.loads(config.read_text(encoding="utf-8"))["datasets"]

    alpaca = load_dataset(
        SFT_DATASET,
        split="train",
        revision=revisions[SFT_DATASET],
    )

    sft_records = [from_alpaca(row) for row in alpaca]

    sft_manifest = save_manifest(
        sft_records,
        SFT_DATASET,
        "train",
        revisions[SFT_DATASET],
        "sft_training_source",
    )

    preferences = load_dataset(
        DPO_DATASET,
        split="train",
        revision=revisions[DPO_DATASET],
    )

    dpo_records = []
    skipped = 0

    for row in preferences:
        try:
            dpo_records.append(
                from_preference(
                    {
                        "chosen": row["chosen"],
                        "rejected": row["rejected"],
                    }
                )
            )
        except (ValueError, KeyError, TypeError):
            skipped += 1

    if not dpo_records:
        raise RuntimeError("No valid preference records")

    dpo_manifest = save_manifest(
        dpo_records,
        DPO_DATASET,
        "train",
        revisions[DPO_DATASET],
        "dpo_training_source",
    )

    evaluation = load_dataset(
        DPO_DATASET,
        split="test",
        revision=revisions[DPO_DATASET],
    ).shuffle(seed=SEED)

    candidates = [parse_evaluation_pair(row) for row in evaluation]

    original_records = candidates[EVAL_START : EVAL_START + EVAL_COUNT]

    original_manifest = save_manifest(
        original_records,
        DPO_DATASET,
        "test",
        revisions[DPO_DATASET],
        "evaluation_original",
    )

    blocked_prompts = set(sft_manifest["prompt_hashes"]) | set(dpo_manifest["prompt_hashes"])

    selection = select_clean_indices(
        records=candidates,
        blocked_prompts=blocked_prompts,
        start=EVAL_START,
        count=EVAL_COUNT,
    )

    if not verify_selection(selection, candidates):
        raise RuntimeError("Selection verification failed")

    selected_records = [candidates[index] for index in selection["selected_indices"]]

    evaluation_manifest = save_manifest(
        selected_records,
        DPO_DATASET,
        "test",
        revisions[DPO_DATASET],
        "evaluation",
    )

    original_audits = [
        compare_manifests(
            manifest,
            original_manifest,
        )
        for manifest in (
            sft_manifest,
            dpo_manifest,
        )
    ]

    filtered_audits = [
        compare_manifests(
            manifest,
            evaluation_manifest,
        )
        for manifest in (
            sft_manifest,
            dpo_manifest,
        )
    ]

    passed = all(audit["status"] == "clean_exact_match" for audit in filtered_audits)

    selection["dataset_id"] = DPO_DATASET
    selection["dataset_revision"] = revisions[DPO_DATASET]
    selection["seed"] = SEED
    selection["source_split"] = "test"

    selection["source_manifest_fingerprints"] = {
        "sft": sft_manifest["manifest_fingerprint"],
        "dpo": dpo_manifest["manifest_fingerprint"],
    }

    selection["evaluation_manifest_fingerprint"] = evaluation_manifest["manifest_fingerprint"]

    selection.pop("selection_fingerprint")

    selection["selection_fingerprint"] = fingerprint(selection)

    save_json(
        OUTPUT / "evaluation_selection.json",
        selection,
    )

    save_json(
        OUTPUT / "original_audit.json",
        {
            "comparisons": original_audits,
        },
    )

    save_json(
        OUTPUT / "filtered_audit.json",
        {
            "comparisons": filtered_audits,
            "passed": passed,
        },
    )

    metadata = {
        "audit_type": "retrospective_source_split",
        "historical_adapter_provenance_verified": False,
        "skipped_preference_records": skipped,
        "seed": SEED,
        "evaluation_start": EVAL_START,
        "evaluation_count": EVAL_COUNT,
        "dataset_revisions": revisions,
        "benchmark_id": selection["benchmark_id"],
        "selection_fingerprint": (selection["selection_fingerprint"]),
        "retained_count": selection["retained_count"],
        "excluded_count": selection["excluded_count"],
        "replacement_count": selection["replacement_count"],
        "passed": passed,
    }

    save_json(
        OUTPUT / "metadata.json",
        metadata,
    )

    print()
    print("Benchmark:", selection["benchmark_id"])
    print("Retained:", selection["retained_count"])
    print("Excluded:", selection["excluded_count"])
    print("Replacements:", selection["replacement_count"])
    print("Final examples:", len(selected_records))
    print("Skipped malformed training records:", skipped)
    print("Audit passed:", passed)

    if not passed:
        raise RuntimeError("Filtered evaluation failed contamination audit")


if __name__ == "__main__":
    main()
