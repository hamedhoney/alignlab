import math
import random
from itertools import combinations
from statistics import NormalDist, mean

MODELS = ("base", "sft", "dpo")


def validate_binary(values):
    """Validate a nonempty sequence of binary observations."""
    if not values:
        raise ValueError("Empty observations")

    if any(type(value) is not bool for value in values):
        raise ValueError("Expected boolean observations")


def validate_paired(first, second):
    """Validate paired binary observations."""
    validate_binary(first)
    validate_binary(second)

    if len(first) != len(second):
        raise ValueError("Paired sample sizes differ")


def validate_confidence(confidence):
    """Validate a confidence level."""
    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level")


def wilson_interval(correct, total, confidence=0.95):
    """Calculate a Wilson binomial confidence interval."""
    validate_confidence(confidence)

    if type(total) is not int or total <= 0:
        raise ValueError("Invalid sample size")

    if type(correct) is not int or not 0 <= correct <= total:
        raise ValueError("Invalid success count")

    proportion = correct / total

    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)

    denominator = 1 + z**2 / total

    center = (proportion + z**2 / (2 * total)) / denominator

    radius = (
        z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    )

    return {
        "lower": max(0.0, center - radius),
        "upper": min(1.0, center + radius),
        "confidence": confidence,
        "method": "wilson",
    }


def percentile(values, probability):
    """Calculate a linearly interpolated empirical percentile."""
    if not values:
        raise ValueError("Empty percentile sample")

    if not 0 <= probability <= 1:
        raise ValueError("Invalid percentile probability")

    ordered = sorted(values)

    position = probability * (len(ordered) - 1)

    lower = math.floor(position)
    upper = math.ceil(position)

    weight = position - lower

    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def paired_bootstrap(
    first,
    second,
    iterations=10000,
    seed=42,
    confidence=0.95,
):
    """Bootstrap the paired accuracy difference, second minus first."""
    validate_paired(first, second)
    validate_confidence(confidence)

    if type(iterations) is not int or iterations < 100:
        raise ValueError("At least 100 bootstrap iterations required")

    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid bootstrap seed")

    differences = [int(right) - int(left) for left, right in zip(first, second, strict=True)]

    size = len(differences)

    rng = random.Random(seed)

    estimates = [mean(rng.choices(differences, k=size)) for _ in range(iterations)]

    tail = (1 - confidence) / 2

    return {
        "estimate": mean(differences),
        "lower": percentile(estimates, tail),
        "upper": percentile(estimates, 1 - tail),
        "confidence": confidence,
        "iterations": iterations,
        "seed": seed,
        "method": "paired_percentile_bootstrap",
    }


def discordant_pairs(first, second):
    """Count paired correctness outcomes."""
    validate_paired(first, second)

    counts = {
        "both_correct": 0,
        "first_only": 0,
        "second_only": 0,
        "both_incorrect": 0,
    }

    for left, right in zip(first, second, strict=True):
        if left and right:
            counts["both_correct"] += 1

        elif left:
            counts["first_only"] += 1

        elif right:
            counts["second_only"] += 1

        else:
            counts["both_incorrect"] += 1

    return counts


def exact_mcnemar(first, second):
    """Calculate the exact two-sided McNemar test."""
    counts = discordant_pairs(first, second)

    b = counts["first_only"]
    c = counts["second_only"]

    discordant = b + c

    if discordant == 0:
        p_value = 1.0

    else:
        tail = min(b, c)

        numerator = sum(math.comb(discordant, index) for index in range(tail + 1))

        p_value = min(
            1.0,
            2 * numerator / (2**discordant),
        )

    return {
        **counts,
        "discordant_count": discordant,
        "p_value": p_value,
        "method": "exact_two_sided_mcnemar",
    }


def holm_correction(p_values, alpha=0.05):
    """Apply Holm's family-wise error correction."""
    if not p_values:
        raise ValueError("No p-values supplied")

    if not 0 < alpha < 1:
        raise ValueError("Invalid significance threshold")

    for value in p_values.values():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError("Invalid p-value")

    ordered = sorted(
        p_values.items(),
        key=lambda item: (item[1], item[0]),
    )

    count = len(ordered)

    adjusted = {}
    previous = 0.0

    for index, (name, p_value) in enumerate(ordered):
        corrected = min(
            1.0,
            max(previous, (count - index) * p_value),
        )

        adjusted[name] = {
            "raw_p_value": p_value,
            "adjusted_p_value": corrected,
            "significant": corrected <= alpha,
        }

        previous = corrected

    return adjusted


def extract_correctness(report, require_clean=True):
    """Extract and validate aligned model correctness observations."""
    examples = report.get("examples")

    if type(examples) is not int or examples <= 0:
        raise ValueError("Invalid evaluation example count")

    if require_clean:
        selection = report.get("evaluation_selection")

        if not isinstance(selection, dict):
            raise ValueError("Missing evaluation selection")

        if selection.get("benchmark_id") != "ultrafeedback-clean-v1":
            raise ValueError("Unexpected benchmark identity")

        if selection.get("selected_count") != examples:
            raise ValueError("Benchmark example count mismatch")

        fingerprint = selection.get("selection_fingerprint")

        if fingerprint != ("2a97df3bf9565a3c8f73ca0e20f6492c863496fcdd17f6f03783615d8d79638c"):
            raise ValueError("Benchmark fingerprint mismatch")

    observations = {}

    for model in MODELS:
        result = report[model]
        rows = result["per_example"]

        if len(rows) != examples:
            raise ValueError(f"Example count mismatch: {model}")

        indices = [row["index"] for row in rows]

        if indices != list(range(examples)):
            raise ValueError(f"Invalid example ordering: {model}")

        values = [row["correct"] for row in rows]

        validate_binary(values)

        reported = result["preference_accuracy"]

        if (
            isinstance(reported, bool)
            or not isinstance(reported, (int, float))
            or not math.isfinite(reported)
        ):
            raise ValueError(f"Invalid reported accuracy: {model}")

        if not math.isclose(
            mean(values),
            reported,
            rel_tol=1e-8,
            abs_tol=1e-8,
        ):
            raise ValueError(f"Accuracy mismatch: {model}")

        observations[model] = values

    return observations


def analyze_statistics(
    report,
    iterations=10000,
    seed=42,
    confidence=0.95,
    alpha=0.05,
    require_clean=True,
):
    """Generate paired statistical comparisons for three models."""
    observations = extract_correctness(
        report,
        require_clean=require_clean,
    )

    examples = report["examples"]

    models = {}

    for model, values in observations.items():
        correct = sum(values)

        models[model] = {
            "correct": correct,
            "incorrect": examples - correct,
            "accuracy": correct / examples,
            "confidence_interval": wilson_interval(
                correct,
                examples,
                confidence,
            ),
        }

    comparisons = {}
    p_values = {}

    for first, second in combinations(MODELS, 2):
        name = f"{first}_vs_{second}"

        bootstrap = paired_bootstrap(
            observations[first],
            observations[second],
            iterations=iterations,
            seed=seed,
            confidence=confidence,
        )

        mcnemar = exact_mcnemar(
            observations[first],
            observations[second],
        )

        comparisons[name] = {
            "first_model": first,
            "second_model": second,
            "accuracy_difference": bootstrap["estimate"],
            "accuracy_difference_pp": (100 * bootstrap["estimate"]),
            "paired_confidence_interval": bootstrap,
            "discordant_pairs": mcnemar,
            "raw_p_value": mcnemar["p_value"],
        }

        p_values[name] = mcnemar["p_value"]

    adjusted = holm_correction(p_values, alpha)

    for name, correction in adjusted.items():
        comparisons[name].update(correction)

        difference = comparisons[name]["accuracy_difference"]

        if not correction["significant"]:
            conclusion = "no_significant_difference"

        elif difference > 0:
            conclusion = "second_model_higher_accuracy"

        elif difference < 0:
            conclusion = "first_model_higher_accuracy"

        else:
            conclusion = "equal_accuracy"

        comparisons[name]["conclusion"] = conclusion

    selection = report.get("evaluation_selection", {})

    return {
        "schema_version": 1,
        "experiment_type": "paired_statistical_evaluation",
        "examples": examples,
        "benchmark_id": selection.get("benchmark_id"),
        "selection_fingerprint": selection.get("selection_fingerprint"),
        "configuration": {
            "bootstrap_iterations": iterations,
            "seed": seed,
            "confidence": confidence,
            "alpha": alpha,
            "multiple_comparison_method": "holm",
            "comparison_count": len(comparisons),
        },
        "models": models,
        "comparisons": comparisons,
        "limitations": [
            "Confidence intervals assume independent evaluation pairs.",
            "Bootstrap intervals are marginal, not simultaneous intervals.",
            "Holm correction controls family-wise error across the three tests.",
            "Statistical nonsignificance does not establish equivalence.",
            "Evaluation uncertainty does not measure training-seed variability.",
            "Preference accuracy does not establish general generation quality.",
            "Pair identity relies on the verified upstream evaluation report.",
        ],
        "passed": True,
    }


def render_markdown(result):
    """Generate a statistical evaluation report."""
    lines = [
        "# AlignLab Statistical Evaluation",
        "",
        f"Benchmark: `{result['benchmark_id']}`",
        f"Evaluation examples: {result['examples']:,}",
        "",
        "## Model accuracy",
        "",
        "| Model | Correct | Accuracy | Wilson confidence interval |",
        "|---|---:|---:|---:|",
    ]

    for name, model in result["models"].items():
        interval = model["confidence_interval"]

        lines.append(
            f"| {name} "
            f"| {model['correct']} "
            f"| {model['accuracy']:.2%} "
            f"| {interval['lower']:.2%} to {interval['upper']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Paired comparisons",
            "",
            "| Comparison | Difference (pp) | Bootstrap CI (pp) | Raw p | Holm p | Significant |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )

    for name, comparison in result["comparisons"].items():
        interval = comparison["paired_confidence_interval"]

        lines.append(
            f"| {name} "
            f"| {comparison['accuracy_difference_pp']:+.2f} "
            f"| {100 * interval['lower']:+.2f} "
            f"to {100 * interval['upper']:+.2f} "
            f"| {comparison['raw_p_value']:.6f} "
            f"| {comparison['adjusted_p_value']:.6f} "
            f"| {comparison['significant']} |"
        )

    lines.extend(
        [
            "",
            "## Discordant pairs",
            "",
            "| Comparison | Both correct | First only | Second only | Both incorrect |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for name, comparison in result["comparisons"].items():
        counts = comparison["discordant_pairs"]

        lines.append(
            f"| {name} "
            f"| {counts['both_correct']} "
            f"| {counts['first_only']} "
            f"| {counts['second_only']} "
            f"| {counts['both_incorrect']} |"
        )

    lines.extend(["", "## Limitations", ""])

    lines.extend(f"- {item}" for item in result["limitations"])

    return "\n".join(lines) + "\n"
