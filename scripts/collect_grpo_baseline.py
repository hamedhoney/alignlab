"""Collect and independently rescore the frozen GRPO baseline."""

import argparse
import hashlib
import json
import math
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np

from alignlab.rewards.math_rewards_v2 import score_completion_v2

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    "qwen3-base",
    "sft-research",
    "dpo-research-seed-42",
    "dpo-research-seed-123",
    "dpo-research-seed-456",
]
SELECTION = "eb3d90816a758f8f59ef19903b3506391e1cc41447438a7c6e213774b9ee8250"
AUDIT = "b4d34e877b5fbd5e6d7050f449900a54afcaa669a5cc7a61725fde846ebb0680"
BASE = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
REWARD_FILES = {
    "src/alignlab/rewards/answer_parser.py",
    "src/alignlab/rewards/math_rewards.py",
    "src/alignlab/rewards/math_rewards_v2.py",
    "configs/grpo-rewards-v2.json",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def checked(path):
    require(sha(path) == path.with_suffix(".sha256").read_text().strip(), str(path))
    return load(path)


def verify_rows(rows, records):
    require(len(rows) == len(records), "Record count")
    require(len({r["record_hash"] for r in records}) == len(records), "Duplicate records")
    values = []
    for row, record in zip(rows, records, strict=True):
        require(row["record_hash"] == record["record_hash"], "Record order")
        samples = row["completions"]
        require(len(samples) == 5, "Completion count")
        for c in samples:
            require(isinstance(c["text"], str), "Completion text")
            score = score_completion_v2(c["text"], record["answer"])
            require(c["reward"] == score.reward, "Reward mismatch")
            require(c["parseable"] is score.parseable, "Parser mismatch")
            require(type(c["tokens"]) is int and 0 <= c["tokens"] <= 512, "Token count")
            require(c["budget_reached"] is (c["tokens"] == 512), "Budget mismatch")
            require(math.isfinite(c["seconds"]) and c["seconds"] >= 0, "Timing")
        g = [c["reward"] for c in samples[1:]]
        values.append(
            [
                samples[0]["reward"],
                sum(g) / 4,
                int(any(g)),
                int(0 < sum(g) < 4),
                sum(c["parseable"] for c in samples) / 5,
                sum(c["budget_reached"] for c in samples) / 5,
            ]
        )
    return np.array(values, dtype=float)


def mcnemar(a, b):
    x = int(np.sum((a == 1) & (b == 0)))
    y = int(np.sum((a == 0) & (b == 1)))
    n = x + y
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2**n)


def holm(pvalues):
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def statistics(arrays):
    keys = ["greedy", "sampled_pass1", "pass4", "mixed", "extraction", "budget_reached"]
    n = len(next(iter(arrays.values())))
    indices = np.random.default_rng(42).integers(0, n, size=(10000, n))

    def estimate(a):
        return {
            "value": float(a.mean()),
            "ci95": np.quantile(a[indices].mean(axis=1), [0.025, 0.975]).tolist(),
        }

    models = {
        name: {key: estimate(a[:, i]) for i, key in enumerate(keys)} for name, a in arrays.items()
    }
    pairs = []
    for a, b in combinations(arrays, 2):
        pairs.append(
            {
                "a": a,
                "b": b,
                "differences": {
                    key: estimate(arrays[b][:, i] - arrays[a][:, i])
                    for i, key in enumerate(keys[:3])
                },
                "greedy_p": mcnemar(arrays[a][:, 0], arrays[b][:, 0]),
            }
        )
    for pair, p in zip(pairs, holm([p["greedy_p"] for p in pairs]), strict=True):
        pair["greedy_holm_p"] = p
    return {
        "models": models,
        "pairs": pairs,
        "bootstrap_iterations": 10000,
        "bootstrap_seed": 42,
        "bootstrap_unit": "problem",
        "passed": True,
    }


def collect(source, submission, run, attempt):
    receipt = load(submission / "submission_receipt.json")
    stage = load(submission / "stage_report.json")
    auth = load(submission / "gpu_authorization.json")
    for key in (
        "run_id",
        "kernel_id",
        "selection_fingerprint",
        "audit_fingerprint",
        "notebook_sha256",
        "metadata_sha256",
        "reward_id",
        "reward_inventory",
        "batch_size",
        "planned_completions",
        "official_test_used",
    ):
        require(receipt[key] == stage[key] == auth[key], key)
    require(
        receipt["github_run_id"] == run and receipt["github_run_attempt"] == attempt,
        "Submission identity",
    )
    require(receipt["experiment_type"] == "grpo_baseline_submission", "Receipt type")
    for key in ("passed", "gpu_submitted", "gpu_authorized", "reward_inventory_verified"):
        require(receipt[key] is True, key)
    require(auth["gpu_authorized"] is True and stage["passed"] is True, "Authorization")
    require(receipt["run_id"] == "47698692160-1", "Frozen staging identity")
    require(receipt["kernel_id"] == "hamedhani/alignlab-grpo-baseline", "Kernel")
    require(receipt["models"] == MODELS and receipt["batch_size"] == 4, "Protocol")
    require(receipt["planned_completions"] == 5000, "Budget")
    require(receipt["official_test_used"] is False, "Test usage")
    require(receipt["training_enabled"] is False, "Training enabled")
    require(receipt["reward_id"] == "math-correctness-v2", "Reward version")
    require(set(receipt["reward_inventory"]) == REWARD_FILES, "Reward inventory")
    for name, expected in receipt["reward_inventory"].items():
        require(sha(ROOT / name) == expected, name)
    for name, key in [
        ("grpo_baseline.ipynb", "notebook_sha256"),
        ("kernel-metadata.json", "metadata_sha256"),
    ]:
        require(sha(submission / name) == receipt[key], name)
    require(receipt["selection_fingerprint"] == SELECTION, "Selection")
    require(receipt["audit_fingerprint"] == AUDIT, "Audit")
    audit = load(ROOT / "results/grpo-provenance/audit.json")
    require(
        audit.pop("audit_fingerprint") == AUDIT
        and fingerprint(audit) == AUDIT
        and audit["passed"] is True,
        "Audit content",
    )
    directory = ROOT / "results/grpo-dataset-selection/research" / SELECTION
    selection = load(directory / "selection.json")
    require(
        selection.pop("selection_fingerprint") == SELECTION and fingerprint(selection) == SELECTION,
        "Selection content",
    )
    manifest = load(directory / "manifests/validation.json")
    expected = selection["manifests"]["validation"]
    require(
        manifest.pop("manifest_fingerprint") == expected and fingerprint(manifest) == expected,
        "Manifest",
    )
    records = load(directory / "validation.json")
    require(
        len(records) == 200 and fingerprint(records) == manifest["content_fingerprint"],
        "Validation content",
    )
    report = checked(source / "grpo_baseline.json")
    performance = checked(source / "performance.json")
    require(report["passed"] is True and report["preflight"] is False, "Runtime status")
    require(report["base_revision"] == BASE and report["models"] == MODELS, "Models")
    require(set(report["results"]) == set(MODELS), "Result inventory")
    require(report["performance"] == performance, "Performance mismatch")
    require(set(performance) == {f"{m}/4" for m in MODELS}, "Performance inventory")
    require(set(report["adapter_integrity"]) == set(MODELS[1:]), "Adapter inventory")
    hashes = [v["sha256"] for v in report["adapter_integrity"].values()]
    require(len(set(hashes)) == 4 and all(len(h) == 64 for h in hashes), "Adapter tensors")
    require(set(report["lineage"]) == set(MODELS[2:]), "Lineage inventory")
    require(all(v["passed"] is True for v in report["lineage"].values()), "Lineage")
    arrays = {}
    for name in MODELS:
        partial = checked(source / f"{name}-batch-4.json")
        for payload in (report, partial):
            for key in (
                "run_id",
                "selection_fingerprint",
                "audit_fingerprint",
                "reward_id",
                "reward_inventory",
            ):
                require(payload[key] == receipt[key], key)
        require(
            partial["complete"] is True and partial["model"] == name and partial["batch_size"] == 4,
            "Partial identity",
        )
        rows = report["results"][name]
        require(partial["rows"] == rows, "Partial mismatch")
        arrays[name] = verify_rows(rows, records)
        timing = performance[f"{name}/4"]
        require(
            timing["tokens"] == sum(c["tokens"] for r in rows for c in r["completions"]),
            "Performance tokens",
        )
        require(math.isfinite(timing["seconds"]) and timing["seconds"] > 0, "Performance time")
    result = statistics(arrays)
    result.update(
        run_id=receipt["run_id"],
        submission_run_id=run,
        submission_attempt=attempt,
        reward_id=receipt["reward_id"],
        selection_fingerprint=SELECTION,
        audit_fingerprint=AUDIT,
        completions=5000,
        runtime_verified=True,
        official_test_used=False,
        runtime_sha256=sha(source / "grpo_baseline.json"),
        performance=performance,
    )
    return result


def render(result):
    lines = [
        "# GRPO reasoning baseline",
        "",
        "| Model | Greedy | Pass@1 | Pass@4 | Mixed |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, metrics in result["models"].items():
        cells = [
            f"{metrics[k]['value']:.2%}" for k in ("greedy", "sampled_pass1", "pass4", "mixed")
        ]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines.extend(["", "| A | B | Greedy difference | Holm p |", "|---|---|---:|---:|"])
    for p in result["pairs"]:
        delta = p["differences"]["greedy"]["value"] * 100
        lines.append(f"| {p['a']} | {p['b']} | {delta:+.2f} pp | {p['greedy_holm_p']:.4g} |")
    lines.extend(
        [
            "",
            "Validation only; bootstrap resamples problems, not completions.",
            "Sampled comparisons are descriptive bootstrap intervals, not adjusted tests.",
            "Official test reserved. No additional GPU inference.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    for key in ("source", "submission", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    result = collect(args.source, args.submission, args.run, args.attempt)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ["grpo_baseline", "performance", *[f"{m}-batch-4" for m in MODELS]]:
        for suffix in (".json", ".sha256"):
            path = args.source / (name + suffix)
            shutil.copy2(path, args.output / path.name)
    shutil.copy2(args.submission / "submission_receipt.json", args.output)
    (args.output / "statistics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (args.output / "statistics.md").write_text(render(result))
    inventory = {
        p.name: sha(p)
        for p in sorted(args.output.iterdir())
        if p.is_file() and p.name != "artifact_inventory.json"
    }
    (args.output / "artifact_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(render(result))


if __name__ == "__main__":
    main()
