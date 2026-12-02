import hashlib
import json
import math
import re
from copy import deepcopy
from pathlib import Path

from alignlab.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/dpo-sweep.json"

SMOKE_SECONDS_PER_STEP = 233.4 / 20


def canonical_hash(payload: dict) -> str:
    """Calculate a deterministic configuration fingerprint."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def validate_trial_id(trial_id: str) -> None:
    """Reject invalid trial identifiers."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", trial_id):
        raise ValueError("Invalid trial identifier")


def positive_integer(value, name):
    """Validate positive integer configuration values."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"Invalid positive integer: {name}")


def finite_number(value, name):
    """Validate finite numeric configuration values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid numeric value: {name}")

    if not math.isfinite(value):
        raise ValueError(f"Nonfinite value: {name}")

    return float(value)


def validate_configuration(config: dict) -> None:
    """Validate a complete DPO trial configuration."""
    integer_fields = (
        "training_examples",
        "validation_examples",
        "max_steps",
        "max_length",
        "max_prompt_length",
        "gradient_accumulation_steps",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "logging_steps",
        "eval_steps",
        "save_steps",
    )

    for field in integer_fields:
        positive_integer(config[field], field)

    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("Invalid random seed")

    learning_rate = finite_number(
        config["learning_rate"],
        "learning_rate",
    )

    if not 0 < learning_rate <= 0.01:
        raise ValueError("Invalid learning rate")

    beta = finite_number(config["beta"], "beta")

    if not 0 < beta <= 2:
        raise ValueError("Invalid DPO beta")

    scale = finite_number(
        config["initial_loss_scale"],
        "initial_loss_scale",
    )

    if not 1 <= scale <= 65536:
        raise ValueError("Invalid FP16 loss scale")

    warmup = finite_number(
        config["warmup_ratio"],
        "warmup_ratio",
    )

    if not 0 <= warmup < 1:
        raise ValueError("Invalid warmup ratio")

    gradient_norm = finite_number(
        config["max_grad_norm"],
        "max_grad_norm",
    )

    if gradient_norm <= 0:
        raise ValueError("Invalid gradient clipping threshold")

    if config["max_prompt_length"] >= config["max_length"]:
        raise ValueError("Prompt length must be below context length")

    if config["max_length"] < 128:
        raise ValueError("Context length is too small")

    if config["eval_steps"] > config["max_steps"]:
        raise ValueError("Evaluation interval exceeds training steps")

    if config["save_steps"] > config["max_steps"]:
        raise ValueError("Checkpoint interval exceeds training steps")

    if config["max_steps"] % config["eval_steps"] != 0:
        raise ValueError("Final step must include validation")

    if config["max_steps"] % config["save_steps"] != 0:
        raise ValueError("Final step must include a checkpoint")


class DPOSweep:
    """Manage reproducible DPO hyperparameter configurations."""

    def __init__(self, payload: dict):
        self.payload = deepcopy(payload)
        self.validate()

    @classmethod
    def load(cls, path: Path = CONFIG):
        """Load a sweep configuration."""
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def validate(self) -> None:
        """Validate all configured trials."""
        if self.payload.get("schema_version") != 1:
            raise ValueError("Unsupported sweep schema")

        trials = self.payload.get("trials")

        if not isinstance(trials, dict) or not trials:
            raise ValueError("Sweep must contain trials")

        defaults = self.payload.get("defaults")

        if not isinstance(defaults, dict):
            raise ValueError("Missing sweep defaults")

        fingerprints = set()

        for trial_id, overrides in trials.items():
            validate_trial_id(trial_id)

            if set(overrides) != {"learning_rate", "beta"}:
                raise ValueError(f"Unexpected hyperparameter overrides: {trial_id}")

            config = self.get_trial(trial_id)

            validate_configuration(config)

            fingerprint = canonical_hash(config)

            if fingerprint in fingerprints:
                raise ValueError("Duplicate trial configuration")

            fingerprints.add(fingerprint)

    def get_trial(self, trial_id: str) -> dict:
        """Return a complete trial configuration."""
        validate_trial_id(trial_id)

        if trial_id not in self.payload["trials"]:
            raise KeyError(f"Unknown DPO trial: {trial_id}")

        return deepcopy(
            {
                **self.payload["defaults"],
                **self.payload["trials"][trial_id],
            }
        )

    def list_trials(self) -> list[dict]:
        """List all configured experiments."""
        trials = []

        for trial_id in self.payload["trials"]:
            config = self.get_trial(trial_id)

            trials.append(
                {
                    "trial_id": trial_id,
                    "configuration": config,
                    "configuration_fingerprint": canonical_hash(config),
                    "estimated_runtime_seconds": (config["max_steps"] * SMOKE_SECONDS_PER_STEP),
                }
            )

        return trials

    def resolve_parent(
        self,
        registry: ModelRegistry,
        model_id: str,
    ) -> dict:
        """Resolve a verified SFT parent from the registry."""
        model = registry.get(model_id)

        if model["method"] != "sft":
            raise ValueError("DPO requires an SFT parent")

        if model["status"] != "verified":
            raise ValueError("SFT parent is not verified")

        if model.get("distribution_verified") is not True:
            raise ValueError("SFT parent distribution is not verified")

        config = registry.export_sft_config(model_id)

        return {
            "model_id": model_id,
            "experiment_id": config["experiment_id"],
            "repository": config["repository"],
            "revision": config["revision"],
            "adapter_fingerprint": config["adapter_fingerprint"],
            "manifest_fingerprint": config["manifest_fingerprint"],
            "base_model": config["base_model"],
            "kaggle_dataset": config["kaggle_dataset"],
            "kaggle_dataset_version": model.get("kaggle_dataset_version"),
            "distribution_report": model.get("distribution_report"),
        }

    def build_plan(
        self,
        registry: ModelRegistry,
        parent_id: str | None = None,
    ) -> dict:
        """Build a reproducible sweep plan without GPU submission."""
        parent_id = parent_id or self.payload["default_parent"]

        parent = registry.get(parent_id)

        ready = (
            parent["method"] == "sft"
            and parent["status"] == "verified"
            and parent.get("distribution_verified") is True
        )

        parent_identity = self.resolve_parent(registry, parent_id) if ready else None

        trials = []

        for trial in self.list_trials():
            record = deepcopy(trial)

            record["parent_id"] = parent_id

            record["effective_batch_size"] = (
                record["configuration"]["per_device_train_batch_size"]
                * record["configuration"]["gradient_accumulation_steps"]
            )

            record["experiment_fingerprint"] = (
                canonical_hash(
                    {
                        "parent": parent_identity,
                        "configuration": record["configuration"],
                    }
                )
                if ready
                else None
            )

            trials.append(record)

        total_seconds = sum(trial["estimated_runtime_seconds"] for trial in trials)

        return {
            "schema_version": 1,
            "experiment_type": "dpo_sweep_plan",
            "parent_id": parent_id,
            "parent_status": parent["status"],
            "parent_identity": parent_identity,
            "parent_ready": ready,
            "gpu_submission_enabled": False,
            "trial_count": len(trials),
            "trials": trials,
            "estimated_total_gpu_seconds": total_seconds,
            "estimated_total_gpu_hours": total_seconds / 3600,
            "selection_protocol": {
                "primary": "validation_reward_accuracy",
                "secondary": "validation_reward_margin",
                "require_runtime_audit": True,
                "use_test_benchmark_for_selection": False,
            },
            "limitations": [
                "Runtime estimates extrapolate the DPO smoke test.",
                "Validation overhead may increase runtime.",
                "Dataset selection must be verified before training.",
                "Raw DPO loss is not comparable across beta values.",
                "Reward margins depend on beta scaling.",
            ],
        }
