import math
from itertools import combinations
from statistics import mean

from alignlab.evaluation.context_analysis import (
    context_length,
    experiment_identity,
)
from alignlab.evaluation.reporting import (
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap,
    validate_rows,
)

MODELS = ("base", "sft", "dpo")


def pearson_correlation(
    first: list[float],
    second: list[float],
) -> float | None:
    """Calculate Pearson correlation without external dependencies."""
    if len(first) != len(second) or len(first) < 2:
        raise ValueError("At least two paired observations are required")

    if not all(math.isfinite(value) for value in first + second):
        raise ValueError("Nonfinite correlation input")

    first_mean = mean(first)
    second_mean = mean(second)

    x = [value - first_mean for value in first]
    y = [value - second_mean for value in second]

    numerator = sum(a * b for a, b in zip(x, y, strict=True))

    denominator = math.sqrt(sum(value**2 for value in x) * sum(value**2 for value in y))

    if denominator == 0:
        return None

    return max(-1.0, min(1.0, numerator / denominator))


def average_ranks(values: list[float]) -> list[float]:
    """Assign average ranks to tied observations."""
    ordered = sorted(
        enumerate(values),
        key=lambda item: item[1],
    )

    ranks = [0.0] * len(values)
    start = 0

    while start < len(ordered):
        end = start + 1

        while end < len(ordered) and ordered[end][1] == ordered[start][1]:
            end += 1

        rank = (start + 1 + end) / 2

        for position in range(start, end):
            original_index = ordered[position][0]
            ranks[original_index] = rank

        start = end

    return ranks


def spearman_correlation(
    first: list[float],
    second: list[float],
) -> float | None:
    """Calculate Spearman rank correlation with tie handling."""
    return pearson_correlation(
        average_ranks(first),
        average_ranks(second),
    )


def align_rows(
    first_rows: list[dict],
    second_rows: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Validate and align evaluation rows by example index."""
    first = validate_rows(first_rows)
    second = validate_rows(second_rows)

    first_indices = [row["index"] for row in first]
    second_indices = [row["index"] for row in second]

    if first_indices != second_indices:
        raise ValueError("Evaluation indices do not match")

    return first, second


def prediction_transitions(
    first: list[bool],
    second: list[bool],
) -> dict:
    """Count paired prediction transitions."""
    if len(first) != len(second) or not first:
        raise ValueError("Paired nonempty predictions are required")

    both_correct = 0
    both_incorrect = 0
    improved = 0
    worsened = 0

    for a, b in zip(first, second, strict=True):
        if a and b:
            both_correct += 1
        elif not a and not b:
            both_incorrect += 1
        elif not a and b:
            improved += 1
        else:
            worsened += 1

    count = len(first)

    return {
        "both_correct": both_correct,
        "both_incorrect": both_incorrect,
        "improved": improved,
        "worsened": worsened,
        "flipped": improved + worsened,
        "flip_rate": (improved + worsened) / count,
        "agreement_rate": (both_correct + both_incorrect) / count,
    }


def compare_predictions(
    first_rows: list[dict],
    second_rows: list[dict],
    iterations: int = 5000,
    seed: int = 42,
) -> dict:
    """Calculate paired accuracy and margin statistics."""
    first, second = align_rows(
        first_rows,
        second_rows,
    )

    first_correct = [row["correct"] for row in first]
    second_correct = [row["correct"] for row in second]

    first_margins = [float(row["margin"]) for row in first]

    second_margins = [float(row["margin"]) for row in second]

    transitions = prediction_transitions(
        first_correct,
        second_correct,
    )

    bootstrap = paired_bootstrap(
        first_correct,
        second_correct,
        iterations=iterations,
        seed=seed,
    )

    test = mcnemar_exact(
        first_correct,
        second_correct,
    )

    margin_changes = [
        b - a
        for a, b in zip(
            first_margins,
            second_margins,
            strict=True,
        )
    ]

    return {
        "examples": len(first),
        "reference_accuracy": mean(first_correct),
        "candidate_accuracy": mean(second_correct),
        "accuracy_difference": bootstrap["difference"],
        "difference_ci_lower": bootstrap["ci_lower"],
        "difference_ci_upper": bootstrap["ci_upper"],
        "p_value": test["p_value"],
        "transitions": transitions,
        "reference_mean_margin": mean(first_margins),
        "candidate_mean_margin": mean(second_margins),
        "mean_margin_change": mean(margin_changes),
        "mean_absolute_margin_change": mean(abs(value) for value in margin_changes),
        "pearson_margin_correlation": pearson_correlation(
            first_margins,
            second_margins,
        ),
        "spearman_margin_correlation": spearman_correlation(
            first_margins,
            second_margins,
        ),
    }


def summarize_subset(
    pairs: list[tuple[dict, dict]],
) -> dict:
    """Summarize performance on a fixed paired subset."""
    if not pairs:
        return {
            "examples": 0,
            "reference_accuracy": None,
            "candidate_accuracy": None,
            "accuracy_difference": None,
            "transitions": None,
        }

    first = [a["correct"] for a, _ in pairs]
    second = [b["correct"] for _, b in pairs]

    return {
        "examples": len(pairs),
        "reference_accuracy": mean(first),
        "candidate_accuracy": mean(second),
        "accuracy_difference": mean(second) - mean(first),
        "transitions": prediction_transitions(
            first,
            second,
        ),
    }


def truncation_subgroups(
    first_rows: list[dict],
    second_rows: list[dict],
) -> dict:
    """Compare fixed subsets defined by truncation transitions."""
    first, second = align_rows(
        first_rows,
        second_rows,
    )

    groups = {
        "never_truncated": [],
        "truncation_resolved": [],
        "still_truncated": [],
        "newly_truncated": [],
    }

    for a, b in zip(first, second, strict=True):
        if type(a.get("truncated")) is not bool:
            raise ValueError("Missing reference truncation status")

        if type(b.get("truncated")) is not bool:
            raise ValueError("Missing candidate truncation status")

        if not a["truncated"] and not b["truncated"]:
            group = "never_truncated"
        elif a["truncated"] and not b["truncated"]:
            group = "truncation_resolved"
        elif a["truncated"] and b["truncated"]:
            group = "still_truncated"
        else:
            group = "newly_truncated"

        groups[group].append((a, b))

    return {name: summarize_subset(pairs) for name, pairs in groups.items()}


def validate_experiments(
    reports: list[dict],
) -> dict[int, dict]:
    """Require matching experimental identities and complete rows."""
    if len(reports) < 2:
        raise ValueError("At least two experiments are required")

    identity = experiment_identity(reports[0])
    experiments = {}

    for report in reports:
        if experiment_identity(report) != identity:
            raise ValueError("Incompatible experiment identity")

        length = context_length(report)

        if length in experiments:
            raise ValueError(f"Duplicate context length: {length}")

        expected_indices = list(range(report["examples"]))

        for name in MODELS:
            rows = validate_rows(report[name]["per_example"])

            if [row["index"] for row in rows] != expected_indices:
                raise ValueError(f"Incomplete evaluation: {name}, {length}")

            accuracy = mean(row["correct"] for row in rows)

            if not math.isclose(
                accuracy,
                report[name]["preference_accuracy"],
                abs_tol=1e-8,
            ):
                raise ValueError(f"Accuracy mismatch: {name}, {length}")

        experiments[length] = report

    return experiments


def build_paired_analysis(
    reports: list[dict],
    iterations: int = 5000,
    seed: int = 42,
) -> dict:
    """Analyze context effects and final model differences."""
    experiments = validate_experiments(reports)
    lengths = sorted(experiments)

    context_comparisons = []

    for first_length, second_length in combinations(lengths, 2):
        first = experiments[first_length]
        second = experiments[second_length]

        for name in MODELS:
            first_rows = first[name]["per_example"]
            second_rows = second[name]["per_example"]

            comparison = compare_predictions(
                first_rows,
                second_rows,
                iterations=iterations,
                seed=seed,
            )

            comparison.update(
                {
                    "model": name,
                    "reference_length": first_length,
                    "candidate_length": second_length,
                    "truncation_subgroups": truncation_subgroups(
                        first_rows,
                        second_rows,
                    ),
                }
            )

            context_comparisons.append(comparison)

    holm_adjust(context_comparisons)

    final_length = max(lengths)
    final_report = experiments[final_length]

    model_comparisons = []

    for first, second in combinations(MODELS, 2):
        comparison = compare_predictions(
            final_report[first]["per_example"],
            final_report[second]["per_example"],
            iterations=iterations,
            seed=seed,
        )

        comparison.update(
            {
                "reference_model": first,
                "candidate_model": second,
                "max_length": final_length,
            }
        )

        model_comparisons.append(comparison)

    holm_adjust(model_comparisons)

    return {
        "schema_version": 1,
        "analysis_type": "paired_context_sensitivity",
        "identity": experiment_identity(reports[0]),
        "context_lengths": lengths,
        "final_context_length": final_length,
        "confidence_level": 0.95,
        "bootstrap_iterations": iterations,
        "seed": seed,
        "multiple_testing_correction": "holm",
        "correction_families": {
            "context_comparisons": len(context_comparisons),
            "model_comparisons": len(model_comparisons),
        },
        "context_comparisons": context_comparisons,
        "final_model_comparisons": model_comparisons,
    }
