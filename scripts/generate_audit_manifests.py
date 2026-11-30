import json
from pathlib import Path

from datasets import load_dataset

from alignlab.data.integrity import (
    DatasetRecord,
    build_manifest,
    from_alpaca,
    from_preference,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/dataset-audit"

SEED = 42
EVAL_START = 16
EVAL_COUNT = 500

SFT_DATASET = "yahma/alpaca-cleaned"
DPO_DATASET = "trl-lib/ultrafeedback_binarized"


def save_manifest(
    records: list[DatasetRecord],
    dataset_id: str,
    source_split: str,
    revision: str,
    name: str,
) -> None:
    manifest = build_manifest(
        records=records,
        dataset_id=dataset_id,
        source_split=source_split,
        revision=revision,
        seed=SEED,
        split_name=name,
    )

    path = OUTPUT / f"{name}.json"

    path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"{name}: {len(records)} examples")
    print("Fingerprint:", manifest["manifest_fingerprint"])


def parse_evaluation_pair(row: dict) -> DatasetRecord:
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
    OUTPUT.mkdir(parents=True, exist_ok=True)

    revisions = json.loads((ROOT / "configs/dataset-revisions.json").read_text(encoding="utf-8"))[
        "datasets"
    ]

    alpaca = load_dataset(
        SFT_DATASET,
        split="train",
        revision=revisions[SFT_DATASET],
    )

    save_manifest(
        [from_alpaca(row) for row in alpaca],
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

    records = []
    skipped = 0

    for row in preferences:
        try:
            records.append(
                from_preference(
                    {
                        "chosen": row["chosen"],
                        "rejected": row["rejected"],
                    }
                )
            )
        except (ValueError, KeyError, TypeError):
            skipped += 1

    if not records:
        raise RuntimeError("No valid preference records")

    save_manifest(
        records,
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

    if len(evaluation) < EVAL_START + EVAL_COUNT:
        raise RuntimeError("Insufficient evaluation examples")

    evaluation = evaluation.select(range(EVAL_START, EVAL_START + EVAL_COUNT))

    save_manifest(
        [parse_evaluation_pair(row) for row in evaluation],
        DPO_DATASET,
        "test",
        revisions[DPO_DATASET],
        "evaluation",
    )

    metadata = {
        "audit_type": "retrospective_source_split",
        "historical_adapter_provenance_verified": False,
        "skipped_preference_records": skipped,
        "seed": SEED,
        "evaluation_start": EVAL_START,
        "evaluation_count": EVAL_COUNT,
        "dataset_revisions": revisions,
    }

    (OUTPUT / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Skipped malformed preference records:", skipped)


if __name__ == "__main__":
    main()
