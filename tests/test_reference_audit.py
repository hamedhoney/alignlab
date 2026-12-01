from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from alignlab.reference_audit import (
    active_adapters,
    verify_reference_configuration,
    verify_reference_switching,
)


class FakeModel:
    """Minimal PEFT-compatible adapter switching model."""

    def __init__(self):
        self.active_adapters = ["dpo"]

    def set_adapter(self, name):
        self.active_adapters = [name]


class FakeTrainer:
    """Simulated TRL reference context."""

    def __init__(self, model):
        self.model = model

        self.args = SimpleNamespace(
            model_adapter_name="dpo",
            ref_adapter_name="reference",
        )

        self.ref_model = None
        self.restore_policy = True
        self.reference_target = "reference"

    @contextmanager
    def null_ref_context(self):
        previous = self.model.active_adapters[0]

        self.model.set_adapter(self.reference_target)

        try:
            yield
        finally:
            if self.restore_policy:
                self.model.set_adapter(previous)


@pytest.fixture
def trainer():
    return FakeTrainer(FakeModel())


def test_reference_configuration(trainer):
    result = verify_reference_configuration(trainer)

    assert result["passed"]
    assert result["shared_base_model"]


def test_wrong_policy_adapter(trainer):
    trainer.args.model_adapter_name = "default"

    with pytest.raises(RuntimeError, match="policy"):
        verify_reference_configuration(trainer)


def test_wrong_reference_adapter(trainer):
    trainer.args.ref_adapter_name = "default"

    with pytest.raises(RuntimeError, match="reference"):
        verify_reference_configuration(trainer)


def test_unexpected_separate_reference(trainer):
    trainer.ref_model = object()

    with pytest.raises(RuntimeError, match="shared-model"):
        verify_reference_configuration(trainer)


def test_reference_context_unavailable(trainer):
    trainer.null_ref_context = None

    with pytest.raises(RuntimeError, match="unavailable"):
        verify_reference_configuration(trainer)


def test_reference_switching(trainer):
    result = verify_reference_switching(
        trainer,
        trainer.model,
    )

    assert result["passed"]
    assert result["before"] == ["dpo"]
    assert result["during_reference"] == ["reference"]
    assert result["after"] == ["dpo"]


def test_wrong_reference_switch(trainer):
    trainer.reference_target = "default"

    with pytest.raises(RuntimeError, match="wrong reference"):
        verify_reference_switching(
            trainer,
            trainer.model,
        )


def test_policy_not_restored(trainer):
    trainer.restore_policy = False

    with pytest.raises(RuntimeError, match="restore"):
        verify_reference_switching(
            trainer,
            trainer.model,
        )


def test_normalize_string_adapter():
    model = SimpleNamespace(active_adapters="dpo")

    assert active_adapters(model) == ["dpo"]


def test_normalize_list_adapter():
    model = SimpleNamespace(active_adapters=["dpo"])

    assert active_adapters(model) == ["dpo"]
