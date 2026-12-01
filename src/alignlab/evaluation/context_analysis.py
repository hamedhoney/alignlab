import math
from typing import Any

MODELS = ("base", "sft", "dpo")


def experiment_identity(report: dict) -> dict:
    """Extract experimental conditions that must remain fixed."""
    provenance = report["model_provenance"]
    selection = report["evaluation_selection"]
    protocol = report["scoring_protocol"]

    return {
        "benchmark_id": report["benchmark_id"],
        "selection_fingerprint": selection["selection_fingerprint"],
        "base_model_id": provenance["base_model_id"],
        "base_model_revision": provenance["base_model_revision"],
        "sft_fingerprint": provenance["sft"]["fingerprint"],
        "dpo_fingerprint": provenance["dpo"]["fingerprint"],
        "examples": report["examples"],
        "evaluation_schema": report["evaluation_schema_version"],
        "scoring": report["scoring"],
        "scoring_protocol": protocol,
    }


def context_length(report: dict) -> int:
    """Extract the recorded maximum sequence length."""
    for key in (
        "max_length",
        "max_seq_length",
        "max_sequence_length",
    ):
        if key in report:
            value = report[key]

            if type(value) is int and value > 0:
                return value

    raise ValueError("Report does not record maximum sequence length")


def summarize_context(
    report: dict,
    length: int,
) -> list[dict[str, Any]]:
    """Extract performance and truncation metrics."""
    summaries = []

    for name in MODELS:
        model = report[name]
        truncation = model["truncation"]

        accuracy = float(model["preference_accuracy"])
        pair_rate = float(truncation["pair_rate"])
        seconds = float(model["evaluation_seconds"])

        if not 0 <= accuracy <= 1:
            raise ValueError("Invalid preference accuracy")

        if not 0 <= pair_rate <= 1:
            raise ValueError("Invalid truncation rate")

        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid evaluation duration")

        summaries.append(
            {
                "model": name,
                "max_length": length,
                "examples": report["examples"],
                "accuracy": accuracy,
                "total_logprob_accuracy": model["total_logprob_accuracy"],
                "mean_margin": model["mean_margin"],
                "truncation_rate": pair_rate,
                "prompt_truncation_rate": truncation["prompt_rate"],
                "chosen_truncation_rate": truncation["chosen_rate"],
                "rejected_truncation_rate": truncation["rejected_rate"],
                "untruncated_examples": truncation["untruncated_examples"],
                "untruncated_accuracy": truncation["untruncated_accuracy"],
                "evaluation_seconds": seconds,
                "pairs_per_second": (report["examples"] / seconds),
            }
        )

    return summaries


def build_context_comparison(
    reports: list[dict],
) -> dict[str, Any]:
    """Compare experiments with identical recorded identities."""
    if len(reports) < 2:
        raise ValueError("At least two context-length reports are required")

    reference = experiment_identity(reports[0])
    lengths = set()
    rows = []

    for report in reports:
        identity = experiment_identity(report)

        if identity != reference:
            differences = [key for key in reference if identity[key] != reference[key]]

            raise ValueError(f"Incompatible experiment conditions: {differences}")

        length = context_length(report)

        if length in lengths:
            raise ValueError(f"Duplicate context length: {length}")

        lengths.add(length)

        rows.extend(summarize_context(report, length))

    rows.sort(
        key=lambda row: (
            row["max_length"],
            MODELS.index(row["model"]),
        )
    )

    baseline_length = min(lengths)

    baseline = {row["model"]: row for row in rows if row["max_length"] == baseline_length}

    for row in rows:
        original = baseline[row["model"]]

        row["accuracy_change_pp"] = 100 * (row["accuracy"] - original["accuracy"])

        row["truncation_change_pp"] = 100 * (row["truncation_rate"] - original["truncation_rate"])

        row["runtime_ratio"] = row["evaluation_seconds"] / original["evaluation_seconds"]

    return {
        "schema_version": 1,
        "experiment_type": "context_length_sensitivity",
        "identity": reference,
        "context_lengths": sorted(lengths),
        "baseline_length": baseline_length,
        "results": rows,
    }
