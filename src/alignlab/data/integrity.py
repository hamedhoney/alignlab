import hashlib
import json
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


def normalize_text(text: str) -> str:
    """Normalize Unicode, case, and whitespace for overlap checks."""
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.casefold().split())


def fingerprint(value: Any) -> str:
    """Return a deterministic SHA-256 fingerprint."""
    payload = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_content(value: Any) -> Any:
    """Normalize nested conversational content."""
    if isinstance(value, str):
        return normalize_text(value)

    if isinstance(value, list):
        return [normalize_content(item) for item in value]

    if isinstance(value, dict):
        return {key: normalize_content(item) for key, item in value.items()}

    return value


@dataclass(frozen=True, slots=True)
class DatasetRecord:
    prompt: Any
    chosen: Any
    rejected: Any = None

    @property
    def prompt_hash(self) -> str:
        return fingerprint(normalize_content(self.prompt))

    @property
    def record_hash(self) -> str:
        return fingerprint(
            {
                "prompt": self.prompt,
                "chosen": self.chosen,
                "rejected": self.rejected,
            }
        )

    @property
    def response_hashes(self) -> tuple[str, ...]:
        responses = [self.chosen]

        if self.rejected is not None:
            responses.append(self.rejected)

        return tuple(fingerprint(normalize_content(response)) for response in responses)


def response_text(response: Any) -> Any:
    """Extract assistant text from conversational responses."""
    if isinstance(response, list):
        if len(response) == 1:
            message = response[0]

            if isinstance(message, dict):
                return message.get("content", "")

    return response


def from_alpaca(row: dict) -> DatasetRecord:
    """Convert an Alpaca example to a canonical record."""
    content = row["instruction"]

    if row.get("input", "").strip():
        content += "\n\nInput:\n" + row["input"]

    return DatasetRecord(
        prompt=[{"role": "user", "content": content}],
        chosen=row["output"],
    )


def from_preference(row: dict) -> DatasetRecord:
    """Convert a processed or raw preference example."""
    if "prompt" in row:
        return DatasetRecord(
            prompt=row["prompt"],
            chosen=response_text(row["chosen"]),
            rejected=response_text(row["rejected"]),
        )

    chosen = row["chosen"]
    rejected = row["rejected"]

    if not isinstance(chosen, list):
        raise ValueError("Expected conversational chosen response")

    if not isinstance(rejected, list):
        raise ValueError("Expected conversational rejected response")

    if len(chosen) < 2 or len(rejected) < 2:
        raise ValueError("Incomplete preference conversation")

    if chosen[:-1] != rejected[:-1]:
        raise ValueError("Preference prompts do not match")

    if chosen[-1].get("role") != "assistant":
        raise ValueError("Invalid chosen response role")

    if rejected[-1].get("role") != "assistant":
        raise ValueError("Invalid rejected response role")

    return DatasetRecord(
        prompt=chosen[:-1],
        chosen=chosen[-1]["content"],
        rejected=rejected[-1]["content"],
    )


def duplicate_summary(values: Sequence[str]) -> dict:
    """Summarize duplicate fingerprints."""
    counts = Counter(values)

    return {
        "total": len(values),
        "unique": len(counts),
        "duplicate_groups": sum(count > 1 for count in counts.values()),
        "duplicate_rows": len(values) - len(counts),
    }


def build_manifest(
    records: Sequence[DatasetRecord],
    dataset_id: str,
    source_split: str,
    revision: str | None,
    seed: int,
    split_name: str,
) -> dict:
    """Build a content-addressed manifest for a selected split."""
    prompt_hashes = [record.prompt_hash for record in records]
    record_hashes = [record.record_hash for record in records]

    response_hashes = [value for record in records for value in record.response_hashes]

    manifest = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "source_split": source_split,
        "revision": revision,
        "seed": seed,
        "split_name": split_name,
        "num_examples": len(records),
        "dataset_fingerprint": fingerprint(record_hashes),
        "prompt_duplicates": duplicate_summary(prompt_hashes),
        "record_duplicates": duplicate_summary(record_hashes),
        "prompt_hashes": prompt_hashes,
        "record_hashes": record_hashes,
        "response_hashes": response_hashes,
    }

    manifest["manifest_fingerprint"] = fingerprint(manifest)

    return manifest


def compare_manifests(train: dict, evaluation: dict) -> dict:
    """Measure exact content overlap between two manifests."""
    train_prompts = set(train["prompt_hashes"])
    train_records = set(train["record_hashes"])
    train_responses = set(train["response_hashes"])

    eval_prompts = evaluation["prompt_hashes"]
    eval_records = evaluation["record_hashes"]
    eval_responses = evaluation["response_hashes"]

    prompt_overlap = train_prompts.intersection(eval_prompts)
    record_overlap = train_records.intersection(eval_records)
    response_overlap = train_responses.intersection(eval_responses)

    contaminated_rows = sum(value in train_prompts for value in eval_prompts)

    total = len(eval_prompts)

    return {
        "train_split": train["split_name"],
        "evaluation_split": evaluation["split_name"],
        "train_examples": train["num_examples"],
        "evaluation_examples": total,
        "overlapping_unique_prompts": len(prompt_overlap),
        "overlapping_unique_records": len(record_overlap),
        "overlapping_unique_responses": len(response_overlap),
        "contaminated_evaluation_rows": contaminated_rows,
        "prompt_contamination_rate": (contaminated_rows / total if total else None),
        "prompt_overlap_hashes": sorted(prompt_overlap),
        "record_overlap_hashes": sorted(record_overlap),
        "response_overlap_hashes": sorted(response_overlap),
        "status": (
            "empty_evaluation"
            if not total
            else "contaminated"
            if prompt_overlap or record_overlap
            else "clean_exact_match"
        ),
    }


def verify_manifest(manifest: dict) -> bool:
    """Check whether a manifest has been modified."""
    payload = {key: value for key, value in manifest.items() if key != "manifest_fingerprint"}

    return fingerprint(payload) == manifest.get("manifest_fingerprint")


def deterministic_split(
    records: Sequence[DatasetRecord],
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[DatasetRecord], list[DatasetRecord]]:
    """Assign identical normalized prompts to the same split."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    train = []
    validation = []

    for record in records:
        assignment = fingerprint(
            {
                "seed": seed,
                "prompt_hash": record.prompt_hash,
            }
        )

        fraction = int(assignment[:16], 16) / 2**64

        if fraction < validation_fraction:
            validation.append(record)
        else:
            train.append(record)

    return train, validation
