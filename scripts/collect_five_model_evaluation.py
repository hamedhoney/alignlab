"""Validate and analyze the frozen five-model evaluation."""

import argparse
import hashlib
import itertools
import json
import math
import random
import statistics
from pathlib import Path

IDS = ["qwen3-base", "sft-research", *(f"dpo-research-seed-{s}" for s in (42, 123, 456))]
ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(report, hashes):
    require(set(report["results"]) == set(IDS), "Model inventory mismatch")
    require(len(hashes) == len(set(hashes)) == 500, "Invalid benchmark")
    rows = {}
    for name in IDS:
        result = report["results"][name]
        data = result["per_example"]
        require([r["record_hash"] for r in data] == hashes, "Record order mismatch")
        for i, row in enumerate(data):
            require(row["index"] == i, "Index mismatch")
            for prefix, flag in (("", "correct"), ("total_", "total_correct")):
                suffix = "total_logprob" if prefix else "logprob"
                a, b = (row[f"{side}_{suffix}"] for side in ("chosen", "rejected"))
                margin = row[prefix + "margin"]
                require(all(map(math.isfinite, (a, b, margin))), "Nonfinite score")
                require(math.isclose(a - b, margin, abs_tol=1e-8), "Margin mismatch")
                require(row[flag] is (margin > 0), "Correctness mismatch")
            require(type(row["truncated"]) is bool, "Invalid truncation flag")
        require(
            math.isclose(
                statistics.mean(r["correct"] for r in data), result["preference_accuracy"]
            ),
            "Accuracy mismatch",
        )
        rows[name] = data
    clean = [i for i in range(500) if not any(rows[m][i]["truncated"] for m in IDS)]
    vectors = {m: [int(r["correct"]) for r in rows[m]] for m in IDS}
    pairs = list(itertools.combinations(IDS, 2))
    diffs = [[b - a for a, b in zip(vectors[x], vectors[y], strict=True)] for x, y in pairs]
    rng = random.Random(42)
    samples = [[] for _ in IDS + pairs]
    arrays = list(vectors.values()) + diffs
    for _ in range(10000):
        indices = rng.choices(range(500), k=500)
        for arr, sample in zip(arrays, samples, strict=True):
            sample.append(sum(arr[i] for i in indices) / 500)

    def ci(sample):
        ordered = sorted(sample)
        return [ordered[249], ordered[9749]]

    models = {}
    for j, m in enumerate(IDS):
        models[m] = dict(
            accuracy=statistics.mean(vectors[m]),
            ci95=ci(samples[j]),
            total_accuracy=statistics.mean(r["total_correct"] for r in rows[m]),
            untruncated_accuracy=statistics.mean(vectors[m][i] for i in clean) if clean else None,
        )
    comparisons = []
    for j, ((a, b), delta) in enumerate(zip(pairs, diffs, strict=True)):
        wins, losses = delta.count(1), delta.count(-1)
        n = wins + losses
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
        comparisons.append(
            dict(
                a=a,
                b=b,
                difference=statistics.mean(delta),
                ci95=ci(samples[5 + j]),
                wins=wins,
                losses=losses,
                p=p,
            )
        )
    previous = 0.0
    for i, row in enumerate(sorted(comparisons, key=lambda r: r["p"])):
        previous = max(previous, min(1.0, (10 - i) * row["p"]))
        row["holm_p"] = previous
    seeds = [models[m]["accuracy"] for m in IDS[2:]]
    return dict(
        models=models,
        comparisons=comparisons,
        untruncated_count=len(clean),
        seed_mean=statistics.mean(seeds),
        seed_sd=statistics.stdev(seeds),
        seed_range=[min(seeds), max(seeds)],
        bootstrap_iterations=10000,
        bootstrap_seed=42,
        ties_count_as_incorrect=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = load(args.submission / "submission_receipt.json")
    stage = load(args.submission / "stage_report.json")
    require(
        receipt["gpu_submitted"] is True and receipt["gpu_authorized"] is True,
        "Submission not authorized",
    )
    require(receipt["passed"] is True and stage["passed"] is True, "Failed staging")
    for key in ("run_id", "kernel_id", "notebook_sha256", "models"):
        require(receipt[key] == stage[key], f"Stage mismatch: {key}")
    require(
        digest(args.submission / "five_model_evaluation.ipynb") == stage["notebook_sha256"],
        "Notebook mismatch",
    )
    require(
        digest(args.submission / "kernel-metadata.json") == receipt["metadata_sha256"],
        "Metadata mismatch",
    )
    paths = list(args.source.rglob("five_model_evaluation.json"))
    require(len(paths) == 1, "Expected one evaluation report")
    report = load(paths[0])
    require(report["passed"] is True and report["run_id"] == stage["run_id"], "Runtime mismatch")
    require(report["benchmark_id"] == "ultrafeedback-clean-v1", "Benchmark mismatch")
    require(
        report["selection_fingerprint"]
        == "2a97df3bf9565a3c8f73ca0e20f6492c863496fcdd17f6f03783615d8d79638c",
        "Selection mismatch",
    )
    require(report["max_length"] == 2048, "Context mismatch")
    registry = load(ROOT / "configs/model-registry.json")["models"]
    require(report["base_revision"] == registry[IDS[0]]["revision"], "Base mismatch")
    for m in IDS[1:]:
        entry = registry[m]
        require(entry["distribution_verified"] is True, "Unverified distribution")
        require(report["models"][m]["entry"] == entry, "Registry mismatch")
        for split in ("training", "validation"):
            require(
                report["contamination_audit"][m][split] == {"prompt_hashes": 0, "record_hashes": 0},
                "Contamination",
            )
        require(m in report["adapter_integrity"], "Missing tensor audit")
        if m != IDS[1]:
            require(report["lineage"][m]["passed"] is True, "Lineage failure")
    require(
        len({report["adapter_integrity"][m]["sha256"] for m in IDS[1:]}) == 4,
        "Duplicate tensor fingerprints",
    )
    selection = ROOT / "results/dpo-dataset-selection/sft-research"
    selection /= "929eae28d38cc070f9ce48e04377915624c6241e8e4bb75473ca303b957d69e6"
    benchmark = load(selection / "benchmark_manifest.json")
    result = analyze(report, benchmark["record_hashes"])
    result.update(run_id=stage["run_id"], runtime_report_sha256=digest(paths[0]), passed=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in [("statistics.json", result), ("submission_receipt.json", receipt)]:
        (args.output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (args.output / "five_model_evaluation.json").write_bytes(paths[0].read_bytes())
    lines = [
        "# Five-model held-out evaluation",
        "",
        "| Model | Accuracy | 95% CI |",
        "|---|---:|---:|",
    ]
    for m, v in result["models"].items():
        lo, hi = v["ci95"]
        lines.append(f"| {m} | {v['accuracy']:.2%} | {lo:.2%} to {hi:.2%} |")
    lines += ["", "| A | B | B minus A | Holm p |", "|---|---|---:|---:|"]
    for r in result["comparisons"]:
        lines.append(f"| {r['a']} | {r['b']} | {r['difference']:+.2%} | {r['holm_p']:.4g} |")
    lines += [
        "",
        "Conditional likelihood ranking, not human generation quality.",
        "Intervals condition on trained adapters and assume independent benchmark pairs.",
    ]
    (args.output / "statistics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
