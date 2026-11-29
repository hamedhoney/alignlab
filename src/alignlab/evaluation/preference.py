from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean


def load_results(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Evaluation must be a JSON object")
    models = [name for name in ("base", "sft", "dpo") if name in data]
    if len(models) < 2:
        raise ValueError("Expected at least two of base, sft, dpo")
    n = data.get("examples")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("examples must be a positive integer")
    for name in models:
        record = data[name]
        rows = record.get("per_example")
        if not isinstance(rows, list) or len(rows) != n:
            raise ValueError(f"{name}: expected {n} per_example records")
        indices = []
        for row in rows:
            idx = row.get("index")
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise ValueError(f"{name}: invalid example index")
            indices.append(idx)
            chosen = row.get("chosen_logprob")
            rejected = row.get("rejected_logprob")
            margin = row.get("margin")
            if any(
                not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x)
                for x in (chosen, rejected, margin)
            ):
                raise ValueError(f"{name}: nonfinite or missing score")
            if not math.isclose(chosen - rejected, margin, abs_tol=1e-5):
                raise ValueError(f"{name}: inconsistent margin at {idx}")
            if type(row.get("correct")) is not bool or row["correct"] != (margin > 0):
                raise ValueError(f"{name}: inconsistent correctness at {idx}")
        if len(set(indices)) != n:
            raise ValueError(f"{name}: duplicate indices")
        if not math.isclose(
            mean(row["correct"] for row in rows), record["preference_accuracy"], abs_tol=1e-6
        ):
            raise ValueError(f"{name}: aggregate accuracy does not match records")
    index_sets = [{row["index"] for row in data[name]["per_example"]} for name in models]
    if any(indices != index_sets[0] for indices in index_sets[1:]):
        raise ValueError("Model evaluations have different example indices")
    return data


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> list[float]:
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - radius), min(1.0, center + radius)]


def paired_bootstrap(
    a: list[bool], b: list[bool], *, iterations: int = 10000, seed: int = 42
) -> list[float]:
    if len(a) != len(b) or not a or iterations < 100:
        raise ValueError("Paired samples must be nonempty, equal length, with >=100 iterations")
    rng = random.Random(seed)
    n = len(a)
    differences = sorted(
        sum(int(b[j]) - int(a[j]) for j in (rng.randrange(n) for _ in range(n))) / n
        for _ in range(iterations)
    )
    return [differences[int(0.025 * (iterations - 1))], differences[int(0.975 * (iterations - 1))]]


def analyze(data: dict, *, iterations: int = 10000, seed: int = 42) -> dict:
    models = [name for name in ("base", "sft", "dpo") if name in data]
    by_model = {name: {row["index"]: row for row in data[name]["per_example"]} for name in models}
    indices = sorted(by_model[models[0]])
    summaries = {}
    for name in models:
        rows = [by_model[name][idx] for idx in indices]
        successes = sum(row["correct"] for row in rows)
        summaries[name] = {
            "correct": successes,
            "total": len(rows),
            "accuracy": successes / len(rows),
            "accuracy_wilson_95": wilson_interval(successes, len(rows)),
            "mean_margin": mean(row["margin"] for row in rows),
            "incorrect_indices": [row["index"] for row in rows if not row["correct"]],
        }
    comparisons = {}
    for a, b in (("base", "sft"), ("base", "dpo"), ("sft", "dpo")):
        if a not in by_model or b not in by_model:
            continue
        aa = [by_model[a][i]["correct"] for i in indices]
        bb = [by_model[b][i]["correct"] for i in indices]
        comparisons[f"{b}_minus_{a}"] = {
            "accuracy_difference": mean(bb) - mean(aa),
            "paired_bootstrap_95": paired_bootstrap(aa, bb, iterations=iterations, seed=seed),
            "improved_indices": [
                i for i in indices if not by_model[a][i]["correct"] and by_model[b][i]["correct"]
            ],
            "regressed_indices": [
                i for i in indices if by_model[a][i]["correct"] and not by_model[b][i]["correct"]
            ],
        }
    return {
        "source_experiment": data.get("experiment"),
        "examples": len(indices),
        "confidence_level": 0.95,
        "bootstrap_iterations": iterations,
        "seed": seed,
        "models": summaries,
        "paired_comparisons": comparisons,
        "limitations": [
            "Exploratory analysis of a small, selected sample; do not infer general capability.",
            "Paired bootstrap assumes independent sampled examples "
            "and does not correct for multiple comparisons.",
            "Preference ranking of teacher-forced responses is not a generation win rate.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = analyze(load_results(args.input), iterations=args.iterations, seed=args.seed)
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
