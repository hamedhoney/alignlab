import math
from statistics import mean


def finite_number(value, name):
    """Validate a finite numeric metric."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid numeric metric: {name}")

    if not math.isfinite(value):
        raise ValueError(f"Nonfinite metric: {name}")

    return float(value)


def require_equal(actual, expected, name):
    """Reject inconsistent experiment identities."""
    if actual != expected:
        raise ValueError(f"Experiment mismatch: {name}")


def require_passed(payload, name):
    """Require successful verification."""
    if payload.get("passed") is not True:
        raise ValueError(f"Verification failed: {name}")


def validate_metrics(metrics):
    """Validate recorded training and evaluation metrics."""
    for key, value in metrics.items():
        if isinstance(value, bool):
            continue

        if isinstance(value, (int, float)):
            finite_number(value, key)

        if "accuracy" in key or "accuracies" in key:
            accuracy = finite_number(value, key)

            if not 0 <= accuracy <= 1:
                raise ValueError(f"Invalid accuracy: {key}")

        if key in {"loss", "eval_loss", "grad_norm"}:
            if finite_number(value, key) < 0:
                raise ValueError(f"Negative metric: {key}")


def validate_report(experiment, report):
    """Validate a completed DPO experiment."""
    require_equal(
        experiment["schema_version"],
        1,
        "experiment schema",
    )

    require_equal(
        report["schema_version"],
        1,
        "report schema",
    )

    require_equal(
        experiment["experiment_type"],
        "frozen_dpo_hyperparameter_trial",
        "experiment type",
    )

    require_equal(
        report["experiment_type"],
        "dpo_hyperparameter_trial",
        "report type",
    )

    require_passed(report, "training report")

    for key in (
        "run_id",
        "trial_id",
        "experiment_fingerprint",
        "parent",
        "configuration",
    ):
        require_equal(
            report[key],
            experiment[key],
            key,
        )

    config = experiment["configuration"]
    selection = experiment["dataset_selection"]

    require_passed(
        selection["contamination_audit"],
        "contamination audit",
    )

    preflight = report["preflight"]

    require_passed(preflight, "training preflight")

    for key in (
        "run_id",
        "trial_id",
        "experiment_fingerprint",
        "parent",
        "configuration",
    ):
        require_equal(
            preflight[key],
            experiment[key],
            f"preflight {key}",
        )

    frozen = preflight["frozen_dataset_verification"]

    require_passed(frozen, "frozen dataset")

    require_equal(
        frozen["selection_fingerprint"],
        selection["selection_fingerprint"],
        "selection fingerprint",
    )

    for split in ("training", "validation"):
        key = f"{split}_examples"

        require_equal(
            frozen[key],
            config[key],
            key,
        )

        require_equal(
            preflight[key],
            config[key],
            f"preflight {key}",
        )

    for key in (
        "ordered_prompt_fingerprints_verified",
        "ordered_record_fingerprints_verified",
    ):
        if frozen.get(key) is not True:
            raise ValueError(f"Dataset verification failed: {key}")

    require_equal(
        report["global_step"],
        config["max_steps"],
        "completed optimizer steps",
    )

    require_equal(
        report["expected_steps"],
        config["max_steps"],
        "expected optimizer steps",
    )

    for key in (
        "policy_updated",
        "reference_unchanged",
        "training_audit_passed",
    ):
        if report.get(key) is not True:
            raise ValueError(f"Runtime audit failed: {key}")

    initial_loss = finite_number(
        preflight["initial_loss"],
        "initial_loss",
    )

    if abs(initial_loss - math.log(2)) > 0.05:
        raise ValueError("Unexpected initial DPO loss")

    require_equal(
        preflight["configured_loss_scale"],
        config["initial_loss_scale"],
        "initial FP16 loss scale",
    )

    final_scale = finite_number(
        report["final_loss_scale"],
        "final_loss_scale",
    )

    if final_scale <= 0:
        raise ValueError("Invalid final FP16 loss scale")

    history = report["training_history"]

    if not isinstance(history, list) or not history:
        raise ValueError("Missing training history")

    previous_step = -1

    for entry in history:
        step = entry.get("step")

        if type(step) is not int:
            raise ValueError("Invalid training history step")

        if not previous_step <= step <= config["max_steps"]:
            raise ValueError("Invalid training history ordering")

        previous_step = step

        validate_metrics(entry)

    validate_metrics(report["final_validation_metrics"])

    return True


def extract_curves(history):
    """Extract unique observations by optimizer step."""
    training = {}
    validation = {}
    gradients = {}

    for entry in history:
        step = entry["step"]

        if "loss" in entry:
            training[step] = {
                "step": step,
                "loss": entry["loss"],
                "reward_accuracy": entry.get("rewards/accuracies"),
                "reward_margin": entry.get("rewards/margins"),
                "learning_rate": entry.get("learning_rate"),
            }

        if "eval_loss" in entry:
            validation[step] = {
                "step": step,
                "loss": entry["eval_loss"],
                "reward_accuracy": entry.get("eval_rewards/accuracies"),
                "reward_margin": entry.get("eval_rewards/margins"),
            }

        if "grad_norm" in entry:
            gradients[step] = {
                "step": step,
                "norm": entry["grad_norm"],
            }

    return {
        "training": [training[key] for key in sorted(training)],
        "validation": [validation[key] for key in sorted(validation)],
        "gradients": [gradients[key] for key in sorted(gradients)],
    }


def analyze_dpo(experiment, report):
    """Generate structured DPO training diagnostics."""
    validate_report(experiment, report)

    config = experiment["configuration"]
    preflight = report["preflight"]
    final = report["final_validation_metrics"]

    curves = extract_curves(report["training_history"])

    if not curves["training"]:
        raise ValueError("Missing training loss observations")

    if not curves["validation"]:
        raise ValueError("Missing validation observations")

    if not curves["gradients"]:
        raise ValueError("Missing gradient observations")

    if curves["validation"][-1]["step"] != config["max_steps"]:
        raise ValueError("Missing final validation checkpoint")

    accuracy = finite_number(
        final["eval_rewards/accuracies"],
        "validation reward accuracy",
    )

    margin = finite_number(
        final["eval_rewards/margins"],
        "validation reward margin",
    )

    loss = finite_number(
        final["eval_loss"],
        "validation loss",
    )

    if not math.isclose(
        curves["validation"][-1]["loss"],
        loss,
        rel_tol=1e-6,
        abs_tol=1e-8,
    ):
        raise ValueError("Final validation loss mismatch")

    initial_accuracy = preflight["initial_metrics"].get("eval_rewards/accuracies")

    if initial_accuracy is not None:
        initial_accuracy = finite_number(
            initial_accuracy,
            "initial reward accuracy",
        )

        if not 0 <= initial_accuracy <= 1:
            raise ValueError("Invalid initial reward accuracy")

    gradients = [entry["norm"] for entry in curves["gradients"]]

    summaries = [entry for entry in report["training_history"] if "train_runtime" in entry]

    if len(summaries) != 1:
        raise ValueError("Expected one training runtime summary")

    summary = summaries[0]

    runtime = finite_number(
        summary["train_runtime"],
        "training runtime",
    )

    if runtime <= 0:
        raise ValueError("Invalid training runtime")

    warnings = []

    if report["final_loss_scale"] < config["initial_loss_scale"]:
        warnings.append("FP16 loss scale decreased")

    if any(norm == 0 for norm in gradients):
        warnings.append("Zero logged gradient norm")

    if loss > preflight["initial_loss"]:
        warnings.append("Final DPO loss exceeds initial loss")

    if margin < 0:
        warnings.append("Negative validation reward margin")

    return {
        "schema_version": 1,
        "experiment_type": "dpo_diagnostics",
        "run_id": experiment["run_id"],
        "trial_id": experiment["trial_id"],
        "parent_id": experiment["parent_id"],
        "experiment_fingerprint": experiment["experiment_fingerprint"],
        "selection_fingerprint": experiment["dataset_selection"]["selection_fingerprint"],
        "configuration": config,
        "validation": {
            "initial_loss": preflight["initial_loss"],
            "final_loss": loss,
            "initial_reward_accuracy": initial_accuracy,
            "reward_accuracy": accuracy,
            "reward_margin": margin,
            "beta_normalized_margin": margin / config["beta"],
            "accuracy_change_pp": (
                100 * (accuracy - initial_accuracy) if initial_accuracy is not None else None
            ),
        },
        "stability": {
            "logged_gradient_observations": len(gradients),
            "minimum_gradient_norm": min(gradients),
            "maximum_gradient_norm": max(gradients),
            "mean_gradient_norm": mean(gradients),
            "zero_gradient_observations": sum(norm == 0 for norm in gradients),
            "above_clipping_threshold": sum(norm > config["max_grad_norm"] for norm in gradients),
            "initial_loss_scale": config["initial_loss_scale"],
            "final_loss_scale": report["final_loss_scale"],
            "policy_updated": report["policy_updated"],
            "reference_unchanged": report["reference_unchanged"],
            "training_audit_passed": report["training_audit_passed"],
        },
        "efficiency": {
            "runtime_seconds": runtime,
            "runtime_minutes": runtime / 60,
            "optimizer_steps": report["global_step"],
            "optimizer_steps_per_second": (report["global_step"] / runtime),
            "samples_per_second": summary.get("train_samples_per_second"),
        },
        "curves": curves,
        "warnings": warnings,
        "limitations": [
            "Reward accuracy is relative to the reference policy.",
            "Raw DPO losses are not comparable across beta values.",
            "Normalized margins require identical scoring protocols.",
            "Logged gradients do not represent every optimizer step.",
            "Validation metrics do not establish held-out benchmark quality.",
            "Model weights and standalone audit files require separate verification.",
        ],
        "passed": True,
    }


def render_markdown(diagnostics):
    """Render DPO diagnostics as Markdown."""
    config = diagnostics["configuration"]
    validation = diagnostics["validation"]
    stability = diagnostics["stability"]
    efficiency = diagnostics["efficiency"]

    lines = [
        "# AlignLab DPO Training Diagnostics",
        "",
        f"Run: `{diagnostics['run_id']}`",
        f"Parent: `{diagnostics['parent_id']}`",
        f"Trial: `{diagnostics['trial_id']}`",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Learning rate | {config['learning_rate']:.2e} |",
        f"| Beta | {config['beta']:.3f} |",
        f"| Training examples | {config['training_examples']:,} |",
        f"| Validation examples | {config['validation_examples']:,} |",
        f"| Optimizer steps | {efficiency['optimizer_steps']} |",
        f"| Initial DPO loss | {validation['initial_loss']:.6f} |",
        f"| Final DPO loss | {validation['final_loss']:.6f} |",
        f"| Reward accuracy | {validation['reward_accuracy']:.2%} |",
        f"| Reward margin | {validation['reward_margin']:.6f} |",
        f"| Normalized margin | {validation['beta_normalized_margin']:.6f} |",
        f"| Runtime (minutes) | {efficiency['runtime_minutes']:.2f} |",
        f"| Mean gradient norm | {stability['mean_gradient_norm']:.6f} |",
        f"| Maximum gradient norm | {stability['maximum_gradient_norm']:.6f} |",
        f"| Initial FP16 scale | {stability['initial_loss_scale']} |",
        f"| Final FP16 scale | {stability['final_loss_scale']} |",
        "",
        "## Runtime audit",
        "",
        f"- Policy updated: {stability['policy_updated']}",
        f"- Reference unchanged: {stability['reference_unchanged']}",
        f"- Training audit passed: {stability['training_audit_passed']}",
        "",
        "## Warnings",
        "",
    ]

    if diagnostics["warnings"]:
        lines.extend(f"- {warning}" for warning in diagnostics["warnings"])
    else:
        lines.append("- None detected in recorded metrics.")

    lines.extend(["", "## Limitations", ""])

    lines.extend(f"- {item}" for item in diagnostics["limitations"])

    return "\n".join(lines) + "\n"
