"""Build longer DPO plans without modifying the historical sweep."""

from alignlab.evaluation.dpo_sweep import canonical_hash, validate_configuration


def build_plan(profiles, comparison, sweep, profile, parent):
    """Resolve a complete, fingerprinted comparison into a new training plan."""
    if profiles.get("schema_version") != 1:
        raise ValueError("Unsupported profile schema")
    body = {k: v for k, v in comparison.items() if k != "comparison_fingerprint"}
    if canonical_hash(body) != comparison.get("comparison_fingerprint"):
        raise ValueError("Comparison fingerprint mismatch")
    if (
        comparison.get("experiment_type") != "dpo_hyperparameter_comparison"
        or comparison.get("passed") is not True
        or comparison.get("sweep_complete") is not True
        or comparison.get("missing_trials") != []
        or comparison["selection_protocol"]["held_out_benchmark_used"] is not False
    ):
        raise ValueError("Complete verified validation-only comparison required")
    expected = {t["trial_id"] for t in sweep.list_trials()}
    ranked = comparison["ranked_trials"]
    if len(ranked) != len(expected) or {t["trial_id"] for t in ranked} != expected:
        raise ValueError("Sweep membership mismatch")
    identity = comparison["compatibility_identity"]
    if identity["parent_id"] != parent:
        raise ValueError("Parent mismatch")
    selected = comparison["selected_trial"]
    if selected != ranked[0]["trial_id"]:
        raise ValueError("Selected trial mismatch")
    config = sweep.get_trial(selected)
    for key in ("learning_rate", "beta"):
        if config[key] != ranked[0][key]:
            raise ValueError("Selected hyperparameter mismatch")
    shared = {k: v for k, v in config.items() if k not in {"learning_rate", "beta"}}
    if shared != identity["shared_configuration"]:
        raise ValueError("Sweep configuration mismatch")
    overrides = profiles["profiles"][profile]
    if set(overrides) != {"training_examples", "validation_examples", "max_steps"}:
        raise ValueError("Unexpected profile overrides")
    config = {**config, **overrides}
    validate_configuration(config)
    reuse = all(config[k] == shared[k] for k in ("training_examples", "validation_examples"))
    plan = {
        "schema_version": 1,
        "experiment_type": "dpo_profile_plan",
        "parent_id": parent,
        "profile": profile,
        "selected_trial": selected,
        "comparison_fingerprint": comparison["comparison_fingerprint"],
        "source_selection_fingerprint": identity["selection_fingerprint"],
        "required_selection_fingerprint": identity["selection_fingerprint"] if reuse else None,
        "requires_new_selection": not reuse,
        "configuration": config,
        "estimated_runtime_seconds": ranked[0]["runtime_seconds"]
        * config["max_steps"]
        / ranked[0]["optimizer_steps"],
        "gpu_submitted": False,
    }
    return {**plan, "plan_fingerprint": canonical_hash(plan)}
