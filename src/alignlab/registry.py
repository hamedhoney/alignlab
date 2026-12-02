import json
import re
from copy import deepcopy
from pathlib import Path

METHODS = {"base", "sft", "dpo", "grpo", "orpo"}

STATUSES = {
    "planned",
    "training",
    "pinned",
    "runtime_validated",
    "verified",
    "failed",
}

PARENT_METHODS = {
    "sft": {"base"},
    "dpo": {"sft"},
    "grpo": {"sft", "dpo"},
    "orpo": {"base", "sft"},
}


def require_hash(value, length, name):
    """Validate an immutable hexadecimal identifier."""
    if not isinstance(value, str):
        raise ValueError(f"Missing identifier: {name}")

    if not re.fullmatch(rf"[a-f0-9]{{{length}}}", value):
        raise ValueError(f"Invalid identifier: {name}")


def require_repository(value):
    """Validate a repository identifier."""
    if not isinstance(value, str):
        raise ValueError("Missing repository")

    if not re.fullmatch(r"[\w.-]+/[\w.-]+", value):
        raise ValueError(f"Invalid repository: {value}")


def require_positive_integer(value, name):
    """Validate a positive integer."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"Invalid positive integer: {name}")


class ModelRegistry:
    """Manage verified model identities and lineage."""

    def __init__(self, payload: dict):
        self.payload = deepcopy(payload)
        self.validate()

    @classmethod
    def load(cls, path: Path):
        """Load a registry from JSON."""
        return cls(json.loads(path.read_text(encoding="utf-8")))

    @property
    def models(self):
        """Return registered models."""
        return self.payload["models"]

    def get(self, model_id: str) -> dict:
        """Return an independent copy of a model record."""
        if model_id not in self.models:
            raise KeyError(f"Unknown model: {model_id}")

        return deepcopy(self.models[model_id])

    def lineage(self, model_id: str) -> list[str]:
        """Return model lineage from base to selected model."""
        chain = []
        visited = set()
        current = model_id

        while current is not None:
            if current in visited:
                raise ValueError(f"Cyclic model lineage: {current}")

            visited.add(current)
            chain.append(current)

            record = self.get(current)
            current = record.get("parent")

        return list(reversed(chain))

    def validate(self) -> None:
        """Validate registry schema and model relationships."""
        if self.payload.get("schema_version") != 1:
            raise ValueError("Unsupported registry schema")

        models = self.payload.get("models")

        if not isinstance(models, dict) or not models:
            raise ValueError("Registry must contain models")

        for model_id, model in models.items():
            self.validate_model(model_id, model)

        for model_id in models:
            self.lineage(model_id)

    def validate_model(self, model_id, model):
        """Validate one registered model."""
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", model_id):
            raise ValueError(f"Invalid model ID: {model_id}")

        method = model.get("method")
        status = model.get("status")
        parent = model.get("parent")

        if method not in METHODS:
            raise ValueError(f"Invalid method: {model_id}")

        if status not in STATUSES:
            raise ValueError(f"Invalid status: {model_id}")

        if method == "base":
            if parent is not None:
                raise ValueError("Base model cannot have a parent")

            if status != "pinned":
                raise ValueError("Base model must be pinned")

        else:
            if parent not in self.models:
                raise ValueError(f"Missing parent: {model_id}")

            parent_method = self.models[parent]["method"]

            if parent_method not in PARENT_METHODS[method]:
                raise ValueError(f"Invalid parent method: {model_id}")

            for key in (
                "training_examples",
                "validation_examples",
            ):
                require_positive_integer(
                    model.get(key),
                    key,
                )

        if status in {"pinned", "verified"}:
            require_repository(model.get("repository"))

            require_hash(
                model.get("revision"),
                40,
                "revision",
            )

        if status == "verified":
            if method == "base":
                raise ValueError("Invalid verified base status")

            for key in (
                "adapter_fingerprint",
                "manifest_fingerprint",
            ):
                require_hash(model.get(key), 64, key)

            experiment_id = model.get("experiment_id")

            if not isinstance(experiment_id, str):
                raise ValueError("Missing experiment ID")

            expected = f"{method}-{model['adapter_fingerprint'][:12]}"

            if experiment_id != expected:
                raise ValueError("Experiment ID does not match adapter")

            parent_status = self.models[parent]["status"]

            if parent_status not in {"verified", "pinned"}:
                raise ValueError("Parent is not verified")

        if model.get("distribution_verified"):
            if status != "verified":
                raise ValueError("Distributed adapter must be verified")

            require_repository(model.get("kaggle_dataset"))

        if status == "runtime_validated":
            if model.get("runtime_audit_passed") is not True:
                raise ValueError("Runtime audit has not passed")

    def verified_models(self, method=None) -> list[str]:
        """List verified adapters, optionally by method."""
        return sorted(
            model_id
            for model_id, model in self.models.items()
            if model["status"] == "verified" and (method is None or model["method"] == method)
        )

    def base_model(self, model_id: str) -> dict:
        """Resolve the immutable base model identity."""
        base_id = self.lineage(model_id)[0]
        base = self.get(base_id)

        if base["method"] != "base":
            raise ValueError("Lineage does not end at a base model")

        return {
            "id": base["repository"],
            "revision": base["revision"],
        }

    def export_sft_config(self, model_id: str) -> dict:
        """Export a configuration for existing SFT distribution."""
        model = self.get(model_id)

        if model["method"] != "sft":
            raise ValueError("Expected an SFT adapter")

        if model["status"] != "verified":
            raise ValueError("SFT adapter is not verified")

        require_repository(model.get("kaggle_dataset"))

        return {
            "schema_version": 1,
            "method": "sft",
            "repository": model["repository"],
            "revision": model["revision"],
            "experiment_id": model["experiment_id"],
            "adapter_fingerprint": model["adapter_fingerprint"],
            "manifest_fingerprint": model["manifest_fingerprint"],
            "base_model": self.base_model(model_id),
            "kaggle_dataset": model["kaggle_dataset"],
            "training_examples": model["training_examples"],
            "validation_examples": model["validation_examples"],
        }

    def register_publication(
        self,
        model_id: str,
        report: dict,
        kaggle_dataset: str,
    ) -> None:
        """Register a verified SFT publication report."""
        model = self.get(model_id)

        if model["method"] != "sft":
            raise ValueError("Expected an SFT model")

        if report.get("passed") is not True:
            raise ValueError("Publication verification failed")

        if report.get("method") != "sft":
            raise ValueError("Publication method mismatch")

        local = report["local_verification"]
        remote = report["remote_verification"]

        if local != remote:
            raise ValueError("Local and remote verification differ")

        if remote.get("passed") is not True:
            raise ValueError("Remote verification failed")

        if remote.get("method") != "sft":
            raise ValueError("Remote method mismatch")

        if remote["base_model"] != self.base_model(model_id):
            raise ValueError("Base model identity mismatch")

        datasets = remote["datasets"]

        for split in ("training", "validation"):
            expected = model[f"{split}_examples"]

            if datasets[split]["num_examples"] != expected:
                raise ValueError(f"Dataset size mismatch: {split}")

        require_repository(kaggle_dataset)

        updated = {
            **model,
            "status": "verified",
            "repository": report["repository"],
            "revision": report["revision"],
            "experiment_id": remote["experiment_id"],
            "adapter_fingerprint": remote["adapter_fingerprint"],
            "manifest_fingerprint": remote["manifest_fingerprint"],
            "datasets": deepcopy(datasets),
            "kaggle_dataset": kaggle_dataset,
            "distribution_verified": False,
        }

        if model["status"] == "verified":
            for key in (
                "repository",
                "revision",
                "experiment_id",
                "adapter_fingerprint",
                "manifest_fingerprint",
            ):
                if updated[key] != model[key]:
                    raise ValueError(f"Cannot replace verified identity: {key}")

            if model.get("kaggle_dataset") != kaggle_dataset:
                raise ValueError("Cannot replace verified distribution destination")

            updated["distribution_verified"] = model.get(
                "distribution_verified",
                False,
            )

        candidate = deepcopy(self.payload)
        candidate["models"][model_id] = updated

        validated = ModelRegistry(candidate)
        self.payload = validated.payload

    def summary(self) -> dict:
        """Return registry statistics."""
        methods = {}
        statuses = {}

        for model in self.models.values():
            method = model["method"]
            status = model["status"]

            methods[method] = methods.get(method, 0) + 1
            statuses[status] = statuses.get(status, 0) + 1

        return {
            "schema_version": 1,
            "total_models": len(self.models),
            "methods": methods,
            "statuses": statuses,
            "verified_adapters": self.verified_models(),
        }

    def save(self, path: Path) -> None:
        """Validate and atomically save the registry."""
        self.validate()

        path.parent.mkdir(parents=True, exist_ok=True)

        temporary = path.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(
                self.payload,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary.replace(path)
