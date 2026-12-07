"""Authenticate and collect the five-step GRPO smoke experiment."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from alignlab.rewards.math_rewards_v2 import score_completion_v2


def load(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def collect(source, submission, output, run, attempt):
    receipt = load(submission / "submission_receipt.json")
    report = load(source / "training_report.json")
    rows = load(source / "steps.json")
    require(
        receipt["github_run_id"] == run and receipt["github_run_attempt"] == attempt,
        "Submission identity mismatch",
    )
    require(receipt["experiment_type"] == "grpo_smoke_submission", "Wrong submission type")
    require(receipt["kernel_id"] == "hamedhani/alignlab-grpo-smoke", "Wrong kernel")
    require(receipt["parent_id"] == "sft-research", "Wrong parent")
    for key in (
        "passed",
        "gpu_authorized",
        "gpu_submitted",
        "dataset_verified",
        "provenance_verified",
        "reward_inventory_verified",
    ):
        require(receipt[key] is True, key)
    require(receipt["official_test_used"] is False, "Test exposure")
    for name, key in [
        ("grpo_smoke.ipynb", "notebook_sha256"),
        ("kernel-metadata.json", "metadata_sha256"),
    ]:
        require(sha(submission / name) == receipt[key], key)
    for key in (
        "run_id",
        "selection_fingerprint",
        "audit_fingerprint",
        "configuration",
        "reward_inventory",
        "reward_id",
    ):
        require(report[key] == receipt[key], key)
    require(
        report["passed"] is True and report["reward_id"] == "math-correctness-v2",
        "Runtime failed or wrong reward",
    )
    expected_files = {
        "src/alignlab/rewards/answer_parser.py",
        "src/alignlab/rewards/math_rewards.py",
        "src/alignlab/rewards/math_rewards_v2.py",
        "configs/grpo-rewards-v2.json",
    }
    require(set(report["reward_inventory"]) == expected_files, "Reward inventory mismatch")
    for name, expected in report["reward_inventory"].items():
        require(sha(Path(name)) == expected, name)
    audit = load(Path("results/grpo-provenance/audit.json"))
    require(
        audit.pop("audit_fingerprint") == report["audit_fingerprint"] == digest(audit),
        "Audit fingerprint mismatch",
    )
    require(audit["passed"] is True and not audit["blockers"], "Audit failed")
    selection = report["selection_fingerprint"]
    require(audit["profiles"]["smoke"] == selection, "Wrong selection")
    directory = Path("results/grpo-dataset-selection/smoke") / selection
    plan = load(directory / "selection.json")
    require(plan.pop("selection_fingerprint") == selection == digest(plan), "Selection mismatch")
    manifest = load(directory / "manifests/training.json")
    require(
        manifest.pop("manifest_fingerprint") == plan["manifests"]["training"] == digest(manifest),
        "Manifest mismatch",
    )
    records = load(directory / "training.json")
    require(digest(records) == manifest["content_fingerprint"], "Training content mismatch")
    cfg = report["configuration"]
    require(cfg == load(Path("configs/grpo-profiles.json"))["profiles"]["smoke"], "Config mismatch")
    require(
        len(records) == 32 and len(rows) == cfg["max_steps"] == 5 and cfg["num_generations"] == 4,
        "Smoke budget mismatch",
    )
    order = list(range(len(records)))
    random.Random(cfg["seed"]).shuffle(order)
    rewards = []
    mixed = 0
    for i, row in enumerate(rows):
        record = records[order[i]]
        require(
            row["step"] == i + 1 and row["record_hash"] == record["record_hash"],
            "Training order mismatch",
        )
        require(len(row["completions"]) == len(row["rewards"]) == 4, "Group size mismatch")
        actual = [score_completion_v2(c, record["answer"]).reward for c in row["completions"]]
        require(actual == row["rewards"], "Reward mismatch")
        informative = len(set(actual)) > 1
        require(row["mixed"] is informative, "Mixed group mismatch")
        mixed += informative
        rewards.extend(actual)
        for key in ("loss", "kl", "gradient_norm"):
            require(math.isfinite(row[key]), "Nonfinite diagnostic")
        require(row["gradient_norm"] >= 0 and row["kl"] >= -1e-6, "Invalid diagnostic")
    checks = report["checks"]
    for key in ("policy_updated", "reference_unchanged", "frozen_parameters_unchanged"):
        require(checks[key] is True, key)
    require(checks["informative_groups"] == mixed > 0, "No informative groups")
    require(checks["optimizer_steps"] == 5, "Step count mismatch")
    require(report["initial"]["sha256"] != report["final"]["sha256"], "Policy unchanged")
    require(
        report["initial"]["parameter_count"] == report["final"]["parameter_count"] > 0,
        "Parameter count mismatch",
    )
    inventory = report["adapter_inventory"]
    require(
        set(inventory) == {"adapter_config.json", "adapter_model.safetensors"},
        "Adapter inventory mismatch",
    )
    for name, expected in inventory.items():
        require(sha(source / "adapter/policy" / name) == expected, "Adapter hash mismatch")
    require(
        math.isfinite(report["runtime_seconds"]) and report["runtime_seconds"] > 0,
        "Invalid runtime",
    )
    require(report["peak_memory"] > 0, "Invalid memory")
    result = dict(
        schema_version=1,
        experiment_type="grpo_smoke_collection",
        submission_run_id=run,
        submission_attempt=attempt,
        run_id=report["run_id"],
        mean_reward=sum(rewards) / len(rewards),
        completions=len(rewards),
        informative_groups=mixed,
        optimizer_steps=5,
        runtime_verified=True,
        runtime_seconds=report["runtime_seconds"],
        peak_memory=report["peak_memory"],
        adapter_inventory=inventory,
        passed=True,
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [
        ("collection_report.json", result),
        ("steps.json", rows),
        ("training_report.json", report),
        ("submission_receipt.json", receipt),
    ]:
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("source", "submission", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("run", "attempt"):
        parser.add_argument("--" + arg, required=True)
    args = parser.parse_args()
    collect(args.source, args.submission, args.output, args.run, args.attempt)
