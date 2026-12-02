import math
from copy import deepcopy

from alignlab.evaluation.dpo_sweep import canonical_hash

VARIABLE_PARAMETERS = {
    "learning_rate",
    "beta",
}


def finite_number(value, name):
    """Validate a finite numeric value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid numeric value: {name}")

    if not math.isfinite(value):
        raise ValueError(f"Nonfinite value: {name}")

    return float(value)


def shared_configuration(configuration):
    """Extract parameters that must remain fixed across trials."""
    return {
        key: deepcopy(value)
        for key, value in configuration.items()
        if key not in VARIABLE_PARAMETERS
    }


def validate_diagnostics(report):
    """Validate a completed DPO diagnostics report."""
    if report.get("schema_version") != 1:
        raise ValueError("Unsupported diagnostics schema")

    if report.get("experiment_type") != "dpo_diagnostics":
        raise ValueError("Unexpected diagnostics type")

    if report.get("passed") is not True:
        raise ValueError("Diagnostics verification failed")

    for key in (
        "run_id",
        "trial_id",
        "parent_id",
        "experiment_fingerprint",
        "selection_fingerprint",
    ):
        if not isinstance(report.get(key), str) or not report[key]:
            raise ValueError(f"Missing experiment identity: {key}")

    stability = report["stability"]

    for key in (
        "policy_updated",
        "reference_unchanged",
        "training_audit_passed",
    ):
        if stability.get(key) is not True:
            raise ValueError(f"Runtime audit failed: {key}")

    config = report["configuration"]
    validation = report["validation"]
    efficiency = report["efficiency"]

    beta = finite_number(config["beta"], "beta")

    if beta <= 0:
        raise ValueError("Invalid beta")

    learning_rate = finite_number(
        config["learning_rate"],
        "learning_rate",
    )

    if learning_rate <= 0:
        raise ValueError("Invalid learning rate")

    accuracy = finite_number(
        validation["reward_accuracy"],
        "reward accuracy",
    )

    if not 0 <= accuracy <= 1:
        raise ValueError("Invalid reward accuracy")

    margin = finite_number(
        validation["reward_margin"],
        "reward margin",
    )

    normalized = finite_number(
        validation["beta_normalized_margin"],
        "normalized reward margin",
    )

    if not math.isclose(
        normalized,
        margin / beta,
        rel_tol=1e-8,
        abs_tol=1e-10,
    ):
        raise ValueError("Incorrect normalized reward margin")

    runtime = finite_number(
        efficiency["runtime_seconds"],
        "runtime",
    )

    if runtime <= 0:
        raise ValueError("Invalid runtime")

    if efficiency["optimizer_steps"] != config["max_steps"]:
        raise ValueError("Incomplete optimizer steps")

    for key in (
        "initial_loss_scale",
        "final_loss_scale",
    ):
        scale = finite_number(stability[key], key)

        if scale <= 0:
            raise ValueError(f"Invalid loss scale: {key}")

    if stability["initial_loss_scale"] != config["initial_loss_scale"]:
        raise ValueError("Initial loss scale mismatch")

    return True


def compatibility_identity(report):
    """Build a comparison identity for shared experimental conditions."""
    return {
        "parent_id": report["parent_id"],
        "selection_fingerprint": report["selection_fingerprint"],
        "shared_configuration": shared_configuration(report["configuration"]),
    }


def validate_compatibility(reports):
    """Reject incompatible or duplicate experiments."""
    if not reports:
        raise ValueError("No DPO experiments supplied")

    reference = None
    run_ids = set()
    trial_ids = set()
    fingerprints = set()

    for report in reports:
        validate_diagnostics(report)

        identity = compatibility_identity(report)

        if reference is None:
            reference = identity

        elif identity != reference:
            raise ValueError("Incompatible experiment conditions")

        run_id = report["run_id"]
        trial_id = report["trial_id"]
        fingerprint = report["experiment_fingerprint"]

        if run_id in run_ids:
            raise ValueError("Duplicate experiment run")

        if trial_id in trial_ids:
            raise ValueError("Duplicate trial identifier")

        if fingerprint in fingerprints:
            raise ValueError("Duplicate experiment fingerprint")

        run_ids.add(run_id)
        trial_ids.add(trial_id)
        fingerprints.add(fingerprint)

    return reference


def summarize_trial(report):
    """Extract comparable experiment metrics."""
    config = report["configuration"]
    validation = report["validation"]
    stability = report["stability"]
    efficiency = report["efficiency"]

    return {
        "run_id": report["run_id"],
        "trial_id": report["trial_id"],
        "experiment_fingerprint": report["experiment_fingerprint"],
        "learning_rate": config["learning_rate"],
        "beta": config["beta"],
        "optimizer_steps": efficiency["optimizer_steps"],
        "reward_accuracy": validation["reward_accuracy"],
        "reward_margin": validation["reward_margin"],
        "beta_normalized_margin": validation["beta_normalized_margin"],
        "final_loss": validation["final_loss"],
        "runtime_seconds": efficiency["runtime_seconds"],
        "runtime_minutes": efficiency["runtime_seconds"] / 60,
        "initial_loss_scale": stability["initial_loss_scale"],
        "final_loss_scale": stability["final_loss_scale"],
        "warnings": deepcopy(report["warnings"]),
    }


def rank_trials(trials):
    """Rank trials using validation metrics only."""
    ordered = sorted(
        trials,
        key=lambda trial: (
            -trial["reward_accuracy"],
            -trial["beta_normalized_margin"],
            trial["runtime_seconds"],
            trial["trial_id"],
        ),
    )

    return [
        {
            **deepcopy(trial),
            "rank": index,
        }
        for index, trial in enumerate(ordered, start=1)
    ]


def pareto_frontier(trials):
    """Identify nondominated accuracy, margin, and runtime tradeoffs."""
    frontier = []

    for candidate in trials:
        dominated = False

        for other in trials:
            if candidate["trial_id"] == other["trial_id"]:
                continue

            no_worse = (
                other["reward_accuracy"] >= candidate["reward_accuracy"]
                and other["beta_normalized_margin"] >= candidate["beta_normalized_margin"]
                and other["runtime_seconds"] <= candidate["runtime_seconds"]
            )

            strictly_better = (
                other["reward_accuracy"] > candidate["reward_accuracy"]
                or other["beta_normalized_margin"] > candidate["beta_normalized_margin"]
                or other["runtime_seconds"] < candidate["runtime_seconds"]
            )

            if no_worse and strictly_better:
                dominated = True
                break

        if not dominated:
            frontier.append(candidate["trial_id"])

    return sorted(frontier)


def compare_experiments(
    reports,
    expected_trials=None,
    baseline_id="baseline",
):
    """Compare completed compatible DPO trials."""
    identity = validate_compatibility(reports)

    trials = [summarize_trial(report) for report in reports]

    observed = {trial["trial_id"] for trial in trials}

    expected = set(expected_trials) if expected_trials is not None else observed

    unexpected = observed - expected

    if unexpected:
        raise ValueError(f"Unexpected trials: {sorted(unexpected)}")

    missing = sorted(expected - observed)

    baseline = next(
        (trial for trial in trials if trial["trial_id"] == baseline_id),
        None,
    )

    for trial in trials:
        trial["accuracy_change_pp"] = (
            100 * (trial["reward_accuracy"] - baseline["reward_accuracy"])
            if baseline is not None
            else None
        )

        trial["runtime_ratio"] = (
            trial["runtime_seconds"] / baseline["runtime_seconds"] if baseline is not None else None
        )

    ranked = rank_trials(trials)

    frontier = pareto_frontier(trials)

    for trial in ranked:
        trial["pareto_optimal"] = trial["trial_id"] in frontier

    complete = not missing

    result = {
        "schema_version": 1,
        "experiment_type": "dpo_hyperparameter_comparison",
        "compatibility_identity": identity,
        "compatibility_fingerprint": canonical_hash(identity),
        "expected_trials": sorted(expected),
        "completed_trials": sorted(observed),
        "missing_trials": missing,
        "trial_count": len(trials),
        "sweep_complete": complete,
        "baseline_id": baseline_id,
        "baseline_available": baseline is not None,
        "ranked_trials": ranked,
        "pareto_frontier": frontier,
        "provisional_best_trial": ranked[0]["trial_id"],
        "selected_trial": (ranked[0]["trial_id"] if complete and baseline is not None else None),
        "total_runtime_seconds": sum(trial["runtime_seconds"] for trial in trials),
        "selection_protocol": {
            "primary": "reward_accuracy",
            "secondary": "beta_normalized_margin",
            "tertiary": "runtime_seconds",
            "held_out_benchmark_used": False,
            "raw_dpo_loss_used_for_ranking": False,
        },
        "limitations": [
            "Ranking is descriptive and does not establish significance.",
            "Single-seed trials do not measure training variability.",
            "Reward accuracy is relative to the reference policy.",
            "Normalized margins require identical scoring protocols.",
            "Runtime comparisons depend on comparable hardware.",
            "Exact parent identity requires upstream artifact verification.",
            "Final model quality requires independent held-out evaluation.",
        ],
        "passed": True,
    }

    result["comparison_fingerprint"] = canonical_hash(result)

    return result


def render_markdown(comparison):
    """Generate a readable DPO sweep comparison."""
    lines = [
        "# AlignLab DPO Hyperparameter Comparison",
        "",
        f"Parent: `{comparison['compatibility_identity']['parent_id']}`",
        f"Completed trials: {comparison['trial_count']}",
        f"Sweep complete: {comparison['sweep_complete']}",
        "",
        "| Rank | Trial | LR | Beta | Accuracy | Normalized margin | Runtime |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]

    for trial in comparison["ranked_trials"]:
        lines.append(
            f"| {trial['rank']} "
            f"| {trial['trial_id']} "
            f"| {trial['learning_rate']:.1e} "
            f"| {trial['beta']:.2f} "
            f"| {trial['reward_accuracy']:.2%} "
            f"| {trial['beta_normalized_margin']:.4f} "
            f"| {trial['runtime_minutes']:.2f} min |"
        )

    lines.extend(
        [
            "",
            "## Selection",
            "",
            f"- Provisional best: {comparison['provisional_best_trial']}",
            f"- Selected trial: {comparison['selected_trial']}",
            "- Held-out benchmark used: No",
            "",
            "## Pareto-optimal trials",
            "",
        ]
    )

    lines.extend(f"- {trial}" for trial in comparison["pareto_frontier"])

    if comparison["missing_trials"]:
        lines.extend(["", "## Missing trials", ""])

        lines.extend(f"- {trial}" for trial in comparison["missing_trials"])

    lines.extend(["", "## Limitations", ""])

    lines.extend(f"- {item}" for item in comparison["limitations"])

    return "\n".join(lines) + "\n"
