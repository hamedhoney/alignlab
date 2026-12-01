import math
import random
from statistics import mean, median
from typing import Any

MODELS = ("base", "sft", "dpo")

MODEL_LABELS = {
    "base": "Qwen3-1.7B Base",
    "sft": "AlignLab SFT",
    "dpo": "AlignLab DPO",
}


def wilson_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Calculate a Wilson confidence interval for a proportion."""
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Invalid success or sample count")

    proportion = successes / total
    denominator = 1 + z**2 / total

    center = (proportion + z**2 / (2 * total)) / denominator

    radius = (
        z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    )

    return max(0.0, center - radius), min(1.0, center + radius)


def quantile(values: list[float], probability: float) -> float:
    """Calculate a linearly interpolated quantile."""
    if not values:
        raise ValueError("Cannot calculate an empty quantile")

    if not 0 <= probability <= 1:
        raise ValueError("Probability must be between zero and one")

    ordered = sorted(values)
    position = probability * (len(ordered) - 1)

    lower = math.floor(position)
    upper = math.ceil(position)

    weight = position - lower

    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def mcnemar_exact(
    first: list[bool],
    second: list[bool],
) -> dict[str, Any]:
    """Calculate an exact two-sided McNemar test."""
    if len(first) != len(second) or not first:
        raise ValueError("Paired nonempty samples are required")

    improved = sum(not a and b for a, b in zip(first, second, strict=True))

    worsened = sum(a and not b for a, b in zip(first, second, strict=True))

    discordant = improved + worsened

    if discordant == 0:
        p_value = 1.0
    else:
        numerator = sum(math.comb(discordant, k) for k in range(min(improved, worsened) + 1))

        p_value = min(
            1.0,
            2 * (numerator / 2**discordant),
        )

    return {
        "improved": improved,
        "worsened": worsened,
        "discordant": discordant,
        "p_value": p_value,
    }


def paired_bootstrap(
    first: list[bool],
    second: list[bool],
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate paired accuracy differences and confidence intervals."""
    if len(first) != len(second) or not first:
        raise ValueError("Paired nonempty samples are required")

    if iterations < 1:
        raise ValueError("Bootstrap iterations must be positive")

    differences = [int(b) - int(a) for a, b in zip(first, second, strict=True)]

    rng = random.Random(seed)
    count = len(differences)

    samples = [sum(rng.choices(differences, k=count)) / count for _ in range(iterations)]

    return {
        "difference": mean(differences),
        "ci_lower": quantile(samples, 0.025),
        "ci_upper": quantile(samples, 0.975),
        "iterations": iterations,
        "seed": seed,
    }


def validate_rows(rows: list[dict]) -> list[dict]:
    """Validate and order per-example evaluation records."""
    if not rows:
        raise ValueError("Evaluation records cannot be empty")

    indices = set()

    for row in rows:
        index = row["index"]

        if type(index) is not int or index < 0:
            raise ValueError("Invalid evaluation index")

        if index in indices:
            raise ValueError(f"Duplicate evaluation index: {index}")

        indices.add(index)

        margin = float(row["margin"])

        if not math.isfinite(margin):
            raise ValueError("Nonfinite preference margin")

        if not isinstance(row["correct"], bool):
            raise ValueError("Correctness must be boolean")

        if row["correct"] != (margin > 0):
            raise ValueError("Correctness and margin disagree")

    return sorted(rows, key=lambda row: row["index"])


def summarize_model(
    name: str,
    rows: list[dict],
) -> dict[str, Any]:
    """Summarize a model's evaluation records."""
    rows = validate_rows(rows)

    count = len(rows)
    successes = sum(row["correct"] for row in rows)

    margins = [float(row["margin"]) for row in rows]

    lower, upper = wilson_interval(successes, count)

    summary = {
        "model": name,
        "label": MODEL_LABELS.get(name, name),
        "examples": count,
        "correct": successes,
        "accuracy": successes / count,
        "accuracy_ci_lower": lower,
        "accuracy_ci_upper": upper,
        "mean_margin": mean(margins),
        "median_margin": median(margins),
        "margin_q05": quantile(margins, 0.05),
        "margin_q25": quantile(margins, 0.25),
        "margin_q75": quantile(margins, 0.75),
        "margin_q95": quantile(margins, 0.95),
        "tie_rate": sum(value == 0 for value in margins) / count,
    }

    if all("truncated" in row for row in rows):
        clean = [row for row in rows if not row["truncated"]]

        summary["truncation_rate"] = sum(row["truncated"] for row in rows) / count

        summary["untruncated_examples"] = len(clean)

        summary["untruncated_accuracy"] = mean(row["correct"] for row in clean) if clean else None
    else:
        summary["truncation_rate"] = None
        summary["untruncated_examples"] = None
        summary["untruncated_accuracy"] = None

    return summary


def compare_models(
    first_name: str,
    second_name: str,
    first_rows: list[dict],
    second_rows: list[dict],
    iterations: int = 2000,
) -> dict[str, Any]:
    """Compare models on identical evaluation indices."""
    first = validate_rows(first_rows)
    second = validate_rows(second_rows)

    if [row["index"] for row in first] != [row["index"] for row in second]:
        raise ValueError("Model evaluation indices do not match")

    first_correct = [row["correct"] for row in first]
    second_correct = [row["correct"] for row in second]

    bootstrap = paired_bootstrap(
        first_correct,
        second_correct,
        iterations=iterations,
    )

    test = mcnemar_exact(
        first_correct,
        second_correct,
    )

    return {
        "reference": first_name,
        "candidate": second_name,
        "examples": len(first),
        "accuracy_difference": bootstrap["difference"],
        "difference_ci_lower": bootstrap["ci_lower"],
        "difference_ci_upper": bootstrap["ci_upper"],
        "improved": test["improved"],
        "worsened": test["worsened"],
        "discordant": test["discordant"],
        "p_value": test["p_value"],
        "bootstrap_iterations": iterations,
    }


def holm_adjust(comparisons: list[dict]) -> None:
    """Apply Holm correction to a family of statistical tests."""
    ordered = sorted(
        comparisons,
        key=lambda item: item["p_value"],
    )

    previous = 0.0
    count = len(ordered)

    for index, comparison in enumerate(ordered):
        adjusted = min(
            1.0,
            (count - index) * comparison["p_value"],
        )

        adjusted = max(previous, adjusted)

        comparison["adjusted_p_value"] = adjusted
        comparison["significant"] = adjusted < 0.05

        previous = adjusted


def build_benchmark_report(
    report: dict,
    iterations: int = 2000,
) -> dict[str, Any]:
    """Build a benchmark report from a three-way evaluation."""
    schema = report.get("evaluation_schema_version")

    if schema not in {2, 3}:
        raise ValueError(f"Unsupported evaluation schema: {schema}")

    rows = {name: validate_rows(report[name]["per_example"]) for name in MODELS}

    summaries = [summarize_model(name, rows[name]) for name in MODELS]

    for summary in summaries:
        name = summary["model"]

        if summary["examples"] != report["examples"]:
            raise ValueError(f"Example count mismatch: {name}")

        reported = float(report[name]["preference_accuracy"])

        if not math.isclose(
            summary["accuracy"],
            reported,
            abs_tol=1e-8,
        ):
            raise ValueError(f"Accuracy mismatch: {name}")

    comparisons = [
        compare_models(
            first,
            second,
            rows[first],
            rows[second],
            iterations=iterations,
        )
        for first, second in (
            ("base", "sft"),
            ("base", "dpo"),
            ("sft", "dpo"),
        )
    ]

    holm_adjust(comparisons)

    summaries.sort(key=lambda item: -item["accuracy"])

    previous_accuracy = None
    rank = 0

    for index, summary in enumerate(summaries, start=1):
        if summary["accuracy"] != previous_accuracy:
            rank = index

        summary["rank"] = rank
        previous_accuracy = summary["accuracy"]

    provenance = report.get("model_provenance", {})
    lineage = provenance.get("lineage", {})

    return {
        "schema_version": 1,
        "source_evaluation_schema": schema,
        "run_id": report.get("run_id"),
        "dataset": report.get("dataset"),
        "dataset_provenance": report.get("dataset_provenance"),
        "examples": report["examples"],
        "selection": report.get("selection"),
        "scoring": report.get("scoring"),
        "scoring_protocol": report.get("scoring_protocol"),
        "model_provenance": provenance,
        "lineage_status": lineage.get("status", "not_recorded"),
        "leaderboard": summaries,
        "comparisons": comparisons,
        "confidence_level": 0.95,
        "multiple_testing_correction": "holm",
    }
