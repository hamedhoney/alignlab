from collections.abc import Sequence

from alignlab.data.integrity import DatasetRecord, fingerprint

BENCHMARK_ID = "ultrafeedback-clean-v1"


def select_clean_indices(
    records: Sequence[DatasetRecord],
    blocked_prompts: set[str],
    start: int = 16,
    count: int = 500,
) -> dict:
    """Retain clean original examples and append clean replacements."""
    if start < 0:
        raise ValueError("Selection start cannot be negative")

    if count <= 0:
        raise ValueError("Selection count must be positive")

    if len(records) < start + count:
        raise ValueError("Insufficient candidate examples")

    selected = []
    excluded = []
    replacements = []

    end = start + count

    for index in range(start, end):
        record = records[index]

        if record.prompt_hash in blocked_prompts:
            excluded.append(index)
        else:
            selected.append(index)

    retained_count = len(selected)

    for index in range(end, len(records)):
        if len(selected) == count:
            break

        record = records[index]

        if record.prompt_hash in blocked_prompts:
            continue

        selected.append(index)
        replacements.append(index)

    if len(selected) != count:
        raise RuntimeError(f"Expected {count} clean examples, found {len(selected)}")

    selected_records = [records[index] for index in selected]

    if any(record.prompt_hash in blocked_prompts for record in selected_records):
        raise RuntimeError("Contaminated example survived filtering")

    selection = {
        "schema_version": 1,
        "benchmark_id": BENCHMARK_ID,
        "original_start": start,
        "original_count": count,
        "retained_count": retained_count,
        "excluded_count": len(excluded),
        "replacement_count": len(replacements),
        "selected_count": len(selected),
        "selected_indices": selected,
        "excluded_indices": excluded,
        "replacement_indices": replacements,
        "prompt_hashes": [record.prompt_hash for record in selected_records],
        "record_hashes": [record.record_hash for record in selected_records],
    }

    selection["selection_fingerprint"] = fingerprint(selection)

    return selection


def verify_selection(
    selection: dict,
    records: Sequence[DatasetRecord],
) -> bool:
    """Verify selection metadata and ordered example fingerprints."""
    payload = {key: value for key, value in selection.items() if key != "selection_fingerprint"}

    if fingerprint(payload) != selection.get("selection_fingerprint"):
        return False

    if selection.get("benchmark_id") != BENCHMARK_ID:
        return False

    indices = selection["selected_indices"]

    if len(indices) != selection["selected_count"]:
        return False

    if len(indices) != selection["original_count"]:
        return False

    if len(set(indices)) != len(indices):
        return False

    if any(type(index) is not int or index < 0 or index >= len(records) for index in indices):
        return False

    selected = [records[index] for index in indices]

    return selection["prompt_hashes"] == [record.prompt_hash for record in selected] and selection[
        "record_hashes"
    ] == [record.record_hash for record in selected]
