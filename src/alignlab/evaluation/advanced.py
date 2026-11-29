"""CPU-only statistical diagnostics for saved paired preference evaluations."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, median

from alignlab.evaluation.preference import load_results, wilson_interval


def exact_mcnemar(improved: int, regressed: int) -> float:
    """Two-sided exact binomial McNemar p-value; ties are excluded."""
    if min(improved, regressed) < 0:
        raise ValueError("Discordant counts must be nonnegative")
    n = improved + regressed
    if not n:
        return 1.0
    k = min(improved, regressed)
    return min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k + 1)) / 2**n)


def percentile_interval(values: list[float], confidence: float = 0.95) -> list[float]:
    if not values or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap values or confidence level")
    ordered = sorted(values)
    alpha = (1 - confidence) / 2

    def quantile(p: float) -> float:
        index = (len(ordered) - 1) * p
        lo = math.floor(index)
        hi = math.ceil(index)
        return ordered[lo] * (hi - index) + ordered[hi] * (index - lo) if lo != hi else ordered[lo]

    return [quantile(alpha), quantile(1 - alpha)]


def bootstrap_mean_ci(values: list[float], *, iterations: int, seed: int) -> list[float]:
    if not values or iterations < 100:
        raise ValueError("At least one value and 100 iterations required")
    rng = random.Random(seed)
    n = len(values)
    estimates = [mean(values[rng.randrange(n)] for _ in range(n)) for _ in range(iterations)]
    return percentile_interval(estimates)


def analyze_advanced(data: dict, *, iterations: int = 2000, seed: int = 42) -> dict:
    """Validate data and compute paired comparisons without model execution."""
    # Reuse existing strict record-level validation without reading a second file.
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "report.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        load_results(path)
    names = [name for name in ("base", "sft", "dpo") if name in data]
    records = {name: {r["index"]: r for r in data[name]["per_example"]} for name in names}
    indices = sorted(records[names[0]])
    models = {}
    for name in names:
        rows = [records[name][i] for i in indices]
        correct = sum(row["correct"] for row in rows)
        margins = [row["margin"] for row in rows]
        models[name] = {
            "correct": correct,
            "total": len(indices),
            "accuracy": correct / len(indices),
            "accuracy_wilson_95": wilson_interval(correct, len(indices)),
            "mean_margin": mean(margins),
            "median_margin": median(margins),
            "near_boundary_count_abs_margin_lt_0_05": sum(abs(x) < 0.05 for x in margins),
        }
    comparisons = {}
    for left, right in (("base", "sft"), ("base", "dpo"), ("sft", "dpo")):
        if left not in records or right not in records:
            continue
        delta_correct = [
            int(records[right][i]["correct"]) - int(records[left][i]["correct"]) for i in indices
        ]
        delta_margin = [records[right][i]["margin"] - records[left][i]["margin"] for i in indices]
        improved = [i for i, d in zip(indices, delta_correct, strict=True) if d == 1]
        regressed = [i for i, d in zip(indices, delta_correct, strict=True) if d == -1]
        comparisons[f"{right}_minus_{left}"] = {
            "accuracy_difference": mean(delta_correct),
            "accuracy_difference_bootstrap_95": bootstrap_mean_ci(
                delta_correct, iterations=iterations, seed=seed
            ),
            "mcnemar_exact_p": exact_mcnemar(len(improved), len(regressed)),
            "improved_indices": improved,
            "regressed_indices": regressed,
            "agreement_count": len(indices) - len(improved) - len(regressed),
            "mean_margin_difference": mean(delta_margin),
            "mean_absolute_margin_difference": mean(abs(d) for d in delta_margin),
            "margin_difference_bootstrap_95": bootstrap_mean_ci(
                delta_margin, iterations=iterations, seed=seed + 1
            ),
            "positive_margin_change_count": sum(d > 0 for d in delta_margin),
            "negative_margin_change_count": sum(d < 0 for d in delta_margin),
            "zero_margin_change_count": sum(d == 0 for d in delta_margin),
            "largest_absolute_margin_changes": [
                {"index": i, "difference": delta_margin[j]}
                for j, i in sorted(
                    enumerate(indices), key=lambda pair: abs(delta_margin[pair[0]]), reverse=True
                )[:10]
            ],
        }
    return {
        "analysis_schema_version": 1,
        "source_run_id": data.get("run_id"),
        "source_experiment": data.get("experiment"),
        "examples": len(indices),
        "seed": seed,
        "bootstrap_iterations": iterations,
        "models": models,
        "comparisons": comparisons,
        "limitations": [
            "Teacher-forced, length-normalized preference ranking is not a generation win rate.",
            "Intervals assume sampled examples are independent; repeated prompts may violate this.",
            "Comparisons are exploratory; no multiple-comparison correction is applied.",
            "The official test split should not be used for hyperparameter selection.",
        ],
    }


def render_markdown(result: dict) -> str:
    lines = [
        "# AlignLab: CPU-only paired evaluation analysis",
        "",
        f"Source run: `{result['source_run_id']}`; examples: {result['examples']}",
        "",
        "| Model | Correct | Accuracy | Wilson 95% CI | Mean margin |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in result["models"].items():
        lo, hi = row["accuracy_wilson_95"]
        lines.append(
            f"| {name} | {row['correct']}/{row['total']} | "
            f"{row['accuracy']:.1%} | [{lo:.1%}, {hi:.1%}] | "
            f"{row['mean_margin']:.4f} |"
        )
    lines += [
        "",
        "| Comparison | Accuracy delta | 95% bootstrap CI | McNemar p |",
        "|---|---:|---:|---:|",
    ]
    for name, row in result["comparisons"].items():
        lo, hi = row["accuracy_difference_bootstrap_95"]
        lines.append(
            f"| {name} | {row['accuracy_difference']:+.1%} | "
            f"[{lo:+.1%}, {hi:+.1%}] | {row['mcnemar_exact_p']:.4f} |"
        )
    lines += ["", "## Limitations", ""]
    lines += [f"- {item}" for item in result["limitations"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = analyze_advanced(load_results(args.input), iterations=args.iterations, seed=args.seed)
    for path, content in (
        (args.json_output, json.dumps(report, indent=2) + "\n"),
        (args.markdown_output, render_markdown(report)),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    print(f"Analyzed {report['examples']} examples from {report['source_run_id']}")


if __name__ == "__main__":
    main()
