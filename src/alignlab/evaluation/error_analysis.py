import math
from itertools import combinations
from statistics import mean

from alignlab.evaluation.statistical import (
    exact_mcnemar,
    extract_correctness,
    wilson_interval,
)

MODELS = ("base", "sft", "dpo")

LENGTH_FIELDS = (
    "prompt_tokens",
    "chosen_tokens",
    "rejected_tokens",
    "original_prompt_tokens",
    "original_chosen_tokens",
    "original_rejected_tokens",
)

TRUNCATION_FIELDS = (
    "prompt_truncated",
    "chosen_truncated",
    "rejected_truncated",
    "truncated",
)


def finite_number(value, name):
    """Require a finite numeric value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid numeric value: {name}")

    if not math.isfinite(value):
        raise ValueError(f"Nonfinite value: {name}")

    return float(value)


def validate_row(row):
    """Validate a schema-v3 evaluation observation."""
    for field in LENGTH_FIELDS:
        value = row[field]

        if type(value) is not int or value <= 0:
            raise ValueError(f"Invalid token count: {field}")

    for field in (*TRUNCATION_FIELDS, "correct", "total_correct"):
        if type(row[field]) is not bool:
            raise ValueError(f"Invalid boolean field: {field}")

    for field in (
        "chosen_logprob",
        "rejected_logprob",
        "chosen_total_logprob",
        "rejected_total_logprob",
        "margin",
        "total_margin",
    ):
        finite_number(row[field], field)

    for prefix in ("prompt", "chosen", "rejected"):
        actual = row[f"{prefix}_tokens"]
        original = row[f"original_{prefix}_tokens"]

        if actual > original:
            raise ValueError(f"Token count exceeds original: {prefix}")

        if row[f"{prefix}_truncated"] != (actual < original):
            raise ValueError(f"Inconsistent truncation flag: {prefix}")

    expected_truncated = any(row[field] for field in TRUNCATION_FIELDS if field != "truncated")

    if row["truncated"] != expected_truncated:
        raise ValueError("Inconsistent pair truncation flag")

    expected_margin = row["chosen_logprob"] - row["rejected_logprob"]

    expected_total_margin = row["chosen_total_logprob"] - row["rejected_total_logprob"]

    if not math.isclose(
        row["margin"],
        expected_margin,
        rel_tol=1e-6,
        abs_tol=1e-6,
    ):
        raise ValueError("Inconsistent mean-token margin")

    if not math.isclose(
        row["total_margin"],
        expected_total_margin,
        rel_tol=1e-6,
        abs_tol=1e-5,
    ):
        raise ValueError("Inconsistent total margin")

    if row["correct"] != (row["margin"] > 0):
        raise ValueError("Inconsistent mean-token correctness")

    if row["total_correct"] != (row["total_margin"] > 0):
        raise ValueError("Inconsistent total correctness")


def validate_report(report, require_clean=True):
    """Validate paired observations and shared scoring context."""
    extract_correctness(
        report,
        require_clean=require_clean,
    )

    if report.get("evaluation_schema_version") != 3:
        raise ValueError("Expected evaluation schema version 3")

    reference = report["base"]["per_example"]

    for model in MODELS:
        rows = report[model]["per_example"]

        for row, expected in zip(rows, reference, strict=True):
            validate_row(row)

            for field in (*LENGTH_FIELDS, *TRUNCATION_FIELDS):
                if row[field] != expected[field]:
                    raise ValueError(f"Shared context mismatch: {model}, {field}")

    return True


def summarize_group(rows):
    """Summarize a subgroup without inventing empty-group metrics."""
    count = len(rows)

    if not count:
        return {
            "examples": 0,
            "correct": 0,
            "accuracy": None,
            "total_accuracy": None,
            "mean_margin": None,
            "confidence_interval": None,
        }

    correct = sum(row["correct"] for row in rows)

    return {
        "examples": count,
        "correct": correct,
        "accuracy": correct / count,
        "total_accuracy": mean(row["total_correct"] for row in rows),
        "mean_margin": mean(row["margin"] for row in rows),
        "confidence_interval": wilson_interval(
            correct,
            count,
        ),
    }


def length_difference(row, original=False):
    """Return preferred minus rejected response length."""
    prefix = "original_" if original else ""

    return row[f"{prefix}chosen_tokens"] - row[f"{prefix}rejected_tokens"]


def length_stratification(rows, original=False):
    """Stratify accuracy by relative completion length."""
    groups = {
        "chosen_shorter": [],
        "equal_length": [],
        "chosen_longer": [],
    }

    for row in rows:
        difference = length_difference(
            row,
            original=original,
        )

        if difference < 0:
            group = "chosen_shorter"

        elif difference > 0:
            group = "chosen_longer"

        else:
            group = "equal_length"

        groups[group].append(row)

    return {name: summarize_group(group) for name, group in groups.items()}


def length_preference(rows, score="margin"):
    """Measure preference for shorter or longer scored responses."""
    if score not in {"margin", "total_margin"}:
        raise ValueError("Unsupported scoring margin")

    counts = {
        "shorter_selected": 0,
        "longer_selected": 0,
        "score_ties": 0,
        "equal_length": 0,
    }

    for row in rows:
        difference = length_difference(row)
        margin = row[score]

        if difference == 0:
            counts["equal_length"] += 1
            continue

        if margin == 0:
            counts["score_ties"] += 1
            continue

        chosen_selected = margin > 0
        chosen_shorter = difference < 0

        if chosen_selected == chosen_shorter:
            counts["shorter_selected"] += 1

        else:
            counts["longer_selected"] += 1

    decisive = counts["shorter_selected"] + counts["longer_selected"]

    return {
        **counts,
        "decisive_unequal_length_examples": decisive,
        "shorter_selection_rate": (counts["shorter_selected"] / decisive if decisive else None),
        "longer_selection_rate": (counts["longer_selected"] / decisive if decisive else None),
    }


def pearson_correlation(first, second):
    """Calculate Pearson correlation or return None if undefined."""
    if len(first) != len(second):
        raise ValueError("Correlation sample sizes differ")

    if len(first) < 2:
        return None

    first_mean = mean(first)
    second_mean = mean(second)

    centered_first = [value - first_mean for value in first]

    centered_second = [value - second_mean for value in second]

    numerator = sum(
        left * right
        for left, right in zip(
            centered_first,
            centered_second,
            strict=True,
        )
    )

    denominator = math.sqrt(
        sum(value**2 for value in centered_first) * sum(value**2 for value in centered_second)
    )

    if denominator == 0:
        return None

    return max(
        -1.0,
        min(1.0, numerator / denominator),
    )


def truncation_analysis(rows):
    """Compare truncated and untruncated evaluation examples."""
    truncated = [row for row in rows if row["truncated"]]

    untruncated = [row for row in rows if not row["truncated"]]

    truncated_summary = summarize_group(truncated)
    untruncated_summary = summarize_group(untruncated)

    difference = None

    if truncated and untruncated:
        difference = 100 * (truncated_summary["accuracy"] - untruncated_summary["accuracy"])

    return {
        "truncated": truncated_summary,
        "untruncated": untruncated_summary,
        "truncation_rate": len(truncated) / len(rows),
        "accuracy_difference_pp": difference,
        "prompt_truncation_rate": mean(row["prompt_truncated"] for row in rows),
        "chosen_truncation_rate": mean(row["chosen_truncated"] for row in rows),
        "rejected_truncation_rate": mean(row["rejected_truncated"] for row in rows),
    }


def compare_scoring_methods(rows):
    """Compare mean-token and total-log-probability scoring."""
    primary = [row["correct"] for row in rows]

    secondary = [row["total_correct"] for row in rows]

    disagreements = [row["index"] for row in rows if row["correct"] != row["total_correct"]]

    return {
        "mean_token_accuracy": mean(primary),
        "total_logprob_accuracy": mean(secondary),
        "accuracy_difference_pp": (100 * (mean(primary) - mean(secondary))),
        "disagreement_count": len(disagreements),
        "disagreement_rate": len(disagreements) / len(rows),
        "disagreement_indices": disagreements,
        "paired_test": exact_mcnemar(
            secondary,
            primary,
        ),
    }


def analyze_model(rows):
    """Generate scoring-bias diagnostics for one model."""
    differences = [length_difference(row) for row in rows]

    margins = [row["margin"] for row in rows]

    total_margins = [row["total_margin"] for row in rows]

    untruncated = [row for row in rows if not row["truncated"]]

    return {
        "overall": summarize_group(rows),
        "scored_length_groups": length_stratification(rows),
        "original_length_groups": length_stratification(
            rows,
            original=True,
        ),
        "mean_token_length_preference": length_preference(
            rows,
            score="margin",
        ),
        "total_logprob_length_preference": length_preference(
            rows,
            score="total_margin",
        ),
        "length_margin_correlation": {
            "mean_token": pearson_correlation(
                differences,
                margins,
            ),
            "total_logprob": pearson_correlation(
                differences,
                total_margins,
            ),
        },
        "untruncated_length_preference": {
            "mean_token": length_preference(
                untruncated,
                score="margin",
            ),
            "total_logprob": length_preference(
                untruncated,
                score="total_margin",
            ),
        },
        "truncation": truncation_analysis(rows),
        "scoring_comparison": compare_scoring_methods(rows),
    }


def compare_model_errors(first, second):
    """Identify improvements and regressions on identical examples."""
    if len(first) != len(second):
        raise ValueError("Model sample sizes differ")

    improvements = []
    regressions = []
    persistent_errors = []
    persistent_successes = []

    for left, right in zip(first, second, strict=True):
        if left["index"] != right["index"]:
            raise ValueError("Model example identity mismatch")

        index = left["index"]

        if not left["correct"] and right["correct"]:
            improvements.append(index)

        elif left["correct"] and not right["correct"]:
            regressions.append(index)

        elif not left["correct"] and not right["correct"]:
            persistent_errors.append(index)

        else:
            persistent_successes.append(index)

    return {
        "examples": len(first),
        "improvement_count": len(improvements),
        "regression_count": len(regressions),
        "persistent_error_count": len(persistent_errors),
        "persistent_success_count": len(persistent_successes),
        "improvement_indices": improvements,
        "regression_indices": regressions,
        "persistent_error_indices": persistent_errors,
        "persistent_success_indices": persistent_successes,
        "net_improvements": len(improvements) - len(regressions),
        "net_accuracy_change_pp": (100 * (len(improvements) - len(regressions)) / len(first)),
    }


def analyze_shared_errors(report):
    """Identify common failures and model-specific successes."""
    rows = {model: report[model]["per_example"] for model in MODELS}

    patterns = {
        "000": [],
        "001": [],
        "010": [],
        "011": [],
        "100": [],
        "101": [],
        "110": [],
        "111": [],
    }

    difficult_examples = []

    for index in range(report["examples"]):
        observations = {model: rows[model][index] for model in MODELS}

        pattern = "".join(str(int(observations[model]["correct"])) for model in MODELS)

        patterns[pattern].append(index)

        if pattern == "000":
            margins = {model: observations[model]["margin"] for model in MODELS}

            difficult_examples.append(
                {
                    "index": index,
                    "margins": margins,
                    "mean_margin": mean(margins.values()),
                    "truncated": observations["base"]["truncated"],
                    "chosen_tokens": observations["base"]["chosen_tokens"],
                    "rejected_tokens": observations["base"]["rejected_tokens"],
                }
            )

    difficult_examples.sort(
        key=lambda row: (
            row["mean_margin"],
            row["index"],
        )
    )

    return {
        "model_order": list(MODELS),
        "patterns": {
            pattern: {
                "count": len(indices),
                "indices": indices,
            }
            for pattern, indices in patterns.items()
        },
        "all_correct_count": len(patterns["111"]),
        "all_incorrect_count": len(patterns["000"]),
        "hardest_examples": difficult_examples[:25],
    }


def analyze_errors(report, require_clean=True):
    """Generate comprehensive offline error diagnostics."""
    validate_report(
        report,
        require_clean=require_clean,
    )

    models = {model: analyze_model(report[model]["per_example"]) for model in MODELS}

    comparisons = {}

    for first, second in combinations(MODELS, 2):
        comparisons[f"{first}_vs_{second}"] = compare_model_errors(
            report[first]["per_example"],
            report[second]["per_example"],
        )

    selection = report.get("evaluation_selection", {})

    return {
        "schema_version": 1,
        "experiment_type": "preference_error_analysis",
        "examples": report["examples"],
        "benchmark_id": selection.get("benchmark_id"),
        "selection_fingerprint": selection.get("selection_fingerprint"),
        "models": models,
        "comparisons": comparisons,
        "shared_errors": analyze_shared_errors(report),
        "limitations": [
            "Length preference is descriptive, not causal evidence of bias.",
            "Preferred responses may systematically differ in length.",
            "Truncated and untruncated subsets differ in composition.",
            "Scoring-method p-values are exploratory and unadjusted.",
            "Correlation does not establish causation.",
            "Preference scoring does not measure open-ended generation quality.",
            "Hardest examples are ranked by average model scoring margin.",
        ],
        "passed": True,
    }


def format_percent(value):
    """Format an optional proportion."""
    return "N/A" if value is None else f"{value:.2%}"


def render_markdown(result):
    """Generate a readable error-analysis report."""
    lines = [
        "# AlignLab Preference Error Analysis",
        "",
        f"Benchmark: `{result['benchmark_id']}`",
        f"Examples: {result['examples']:,}",
        "",
        "## Scoring methods",
        "",
        "| Model | Mean-token accuracy | Total accuracy | Disagreement |",
        "|---|---:|---:|---:|",
    ]

    for name, model in result["models"].items():
        scoring = model["scoring_comparison"]

        lines.append(
            f"| {name} "
            f"| {scoring['mean_token_accuracy']:.2%} "
            f"| {scoring['total_logprob_accuracy']:.2%} "
            f"| {scoring['disagreement_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Response-length preference",
            "",
            "| Model | Mean-token shorter rate | Total shorter rate |",
            "|---|---:|---:|",
        ]
    )

    for name, model in result["models"].items():
        primary = model["mean_token_length_preference"]
        secondary = model["total_logprob_length_preference"]

        lines.append(
            f"| {name} "
            f"| {format_percent(primary['shorter_selection_rate'])} "
            f"| {format_percent(secondary['shorter_selection_rate'])} |"
        )

    lines.extend(
        [
            "",
            "## Accuracy by scored response length",
            "",
            "| Model | Chosen shorter | Equal length | Chosen longer |",
            "|---|---:|---:|---:|",
        ]
    )

    for name, model in result["models"].items():
        groups = model["scored_length_groups"]

        shorter = format_percent(groups["chosen_shorter"]["accuracy"])
        equal = format_percent(groups["equal_length"]["accuracy"])
        longer = format_percent(groups["chosen_longer"]["accuracy"])

        lines.append(f"| {name} | {shorter} | {equal} | {longer} |")

    lines.extend(
        [
            "",
            "## Truncation sensitivity",
            "",
            "| Model | Truncation rate | Truncated accuracy | Untruncated accuracy |",
            "|---|---:|---:|---:|",
        ]
    )

    for name, model in result["models"].items():
        truncation = model["truncation"]

        truncated = format_percent(truncation["truncated"]["accuracy"])

        untruncated = format_percent(truncation["untruncated"]["accuracy"])

        lines.append(
            f"| {name} | {truncation['truncation_rate']:.2%} | {truncated} | {untruncated} |"
        )

    lines.extend(
        [
            "",
            "## Model improvements and regressions",
            "",
            "| Comparison | Improvements | Regressions | Net change (pp) |",
            "|---|---:|---:|---:|",
        ]
    )

    for name, comparison in result["comparisons"].items():
        lines.append(
            f"| {name} "
            f"| {comparison['improvement_count']} "
            f"| {comparison['regression_count']} "
            f"| {comparison['net_accuracy_change_pp']:+.2f} |"
        )

    shared = result["shared_errors"]

    lines.extend(
        [
            "",
            "## Shared errors",
            "",
            f"- All models correct: {shared['all_correct_count']}",
            f"- All models incorrect: {shared['all_incorrect_count']}",
            "",
            "## Limitations",
            "",
        ]
    )

    lines.extend(f"- {item}" for item in result["limitations"])

    return "\n".join(lines) + "\n"
