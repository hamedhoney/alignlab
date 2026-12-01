from types import SimpleNamespace

import numpy as np
import pytest

from alignlab.training_audit import (
    adapter_parameters,
    gradient_statistics,
    snapshot_adapter,
    tensor_fingerprint,
    verify_initialization,
    verify_optimizer,
    verify_trainability,
    verify_training_updates,
    weight_update_statistics,
)


class FakeTensor:
    """Minimal tensor interface for CPU-only diagnostic tests."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32).copy()

    @property
    def shape(self):
        return self.values.shape

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def clone(self):
        return FakeTensor(self.values.copy())

    def numpy(self):
        return self.values

    def numel(self):
        return self.values.size

    def abs(self):
        return FakeTensor(np.abs(self.values))

    def max(self):
        return FakeTensor(np.max(self.values))

    def sum(self):
        return FakeTensor(np.sum(self.values))

    def norm(self):
        return FakeTensor(np.linalg.norm(self.values))

    def isfinite(self):
        return FakeTensor(np.isfinite(self.values))

    def all(self):
        return FakeTensor(np.all(self.values))

    def item(self):
        return self.values.item()

    def __sub__(self, other):
        return FakeTensor(self.values - other.values)

    def __ne__(self, other):
        return FakeTensor(self.values != other)


class FakeParameter(FakeTensor):
    """Synthetic trainable or frozen model parameter."""

    def __init__(self, values, requires_grad=False):
        super().__init__(values)
        self.requires_grad = requires_grad
        self.grad = None


class FakeModel:
    """Synthetic model with policy and reference adapters."""

    def __init__(self):
        self.parameters = {
            "layer.base.weight": FakeParameter([1, 2]),
            "layer.lora_A.dpo.weight": FakeParameter(
                [0.1, 0.2],
                requires_grad=True,
            ),
            "layer.lora_B.dpo.weight": FakeParameter(
                [0.3, 0.4],
                requires_grad=True,
            ),
            "layer.lora_A.reference.weight": FakeParameter([0.1, 0.2]),
            "layer.lora_B.reference.weight": FakeParameter([0.3, 0.4]),
        }

    def named_parameters(self):
        return iter(self.parameters.items())


@pytest.fixture
def model():
    return FakeModel()


def test_adapter_parameters(model):
    parameters = adapter_parameters(model, "dpo")

    assert len(parameters) == 2
    assert all(".ADAPTER." in name for name in parameters)


def test_missing_adapter(model):
    with pytest.raises(RuntimeError, match="No parameters"):
        adapter_parameters(model, "missing")


def test_identical_initialization(model):
    result = verify_initialization(model)

    assert result["passed"]
    assert result["maximum_initial_difference"] == 0
    assert result["policy_fingerprint"] == result["reference_fingerprint"]


def test_initialization_mismatch(model):
    parameter = model.parameters["layer.lora_A.dpo.weight"]
    parameter.values[0] += 0.5

    with pytest.raises(RuntimeError, match="identically"):
        verify_initialization(model)


def test_trainability(model):
    result = verify_trainability(model)

    assert result["passed"]
    assert result["trainable_parameters"] == 4
    assert result["reference_trainable_parameters"] == 0


def test_trainable_reference_rejected(model):
    parameter = model.parameters["layer.lora_A.reference.weight"]
    parameter.requires_grad = True

    with pytest.raises(RuntimeError):
        verify_trainability(model)


def test_trainable_base_rejected(model):
    model.parameters["layer.base.weight"].requires_grad = True

    with pytest.raises(RuntimeError, match="Unexpected"):
        verify_trainability(model)


def test_frozen_policy_rejected(model):
    parameter = model.parameters["layer.lora_A.dpo.weight"]
    parameter.requires_grad = False

    with pytest.raises(RuntimeError, match="frozen"):
        verify_trainability(model)


def test_valid_optimizer(model):
    parameters = list(adapter_parameters(model, "dpo").values())

    optimizer = SimpleNamespace(param_groups=[{"params": parameters}])

    result = verify_optimizer(model, optimizer)

    assert result["passed"]


def test_missing_optimizer_parameter(model):
    parameters = list(adapter_parameters(model, "dpo").values())

    optimizer = SimpleNamespace(param_groups=[{"params": parameters[:1]}])

    with pytest.raises(RuntimeError, match="mismatch"):
        verify_optimizer(model, optimizer)


def test_reference_in_optimizer_rejected(model):
    parameters = list(adapter_parameters(model, "dpo").values())

    parameters.extend(adapter_parameters(model, "reference").values())

    optimizer = SimpleNamespace(param_groups=[{"params": parameters}])

    with pytest.raises(RuntimeError, match="mismatch"):
        verify_optimizer(model, optimizer)


def test_nonzero_gradients(model):
    for parameter in adapter_parameters(model, "dpo").values():
        parameter.grad = FakeTensor([0.1, 0.2])

    result = gradient_statistics(model)

    assert result["passed"]
    assert result["nonzero_gradient_tensors"] == 2
    assert result["global_gradient_norm"] > 0


def test_missing_gradients(model):
    result = gradient_statistics(model)

    assert not result["passed"]
    assert result["missing_gradient_tensors"] == 2


def test_zero_gradients(model):
    for parameter in adapter_parameters(model, "dpo").values():
        parameter.grad = FakeTensor([0, 0])

    assert not gradient_statistics(model)["passed"]


def test_nonfinite_gradients(model):
    parameter = model.parameters["layer.lora_A.dpo.weight"]
    parameter.grad = FakeTensor([float("nan"), 0.1])

    result = gradient_statistics(model)

    assert not result["passed"]
    assert result["nonfinite_gradient_tensors"] == 1


def test_snapshot_is_independent(model):
    initial = snapshot_adapter(model, "dpo")
    before = tensor_fingerprint(initial)

    model.parameters["layer.lora_A.dpo.weight"].values[0] += 1

    assert tensor_fingerprint(initial) == before


def test_weight_updates(model):
    initial = snapshot_adapter(model, "dpo")

    model.parameters["layer.lora_A.dpo.weight"].values[0] += 0.1

    result = weight_update_statistics(
        model,
        initial,
        "dpo",
    )

    assert result["changed_elements"] == 1
    assert result["changed_fraction"] == 0.25
    assert result["update_l2_norm"] > 0
    assert result["relative_update_norm"] > 0


def test_valid_training_updates(model):
    policy = snapshot_adapter(model, "dpo")
    reference = snapshot_adapter(model, "reference")

    model.parameters["layer.lora_A.dpo.weight"].values[0] += 0.1

    result = verify_training_updates(
        model,
        policy,
        reference,
    )

    assert result["passed"]
    assert result["policy_updated"]
    assert result["reference_unchanged"]


def test_no_training_updates_rejected(model):
    policy = snapshot_adapter(model, "dpo")
    reference = snapshot_adapter(model, "reference")

    with pytest.raises(RuntimeError, match="did not change"):
        verify_training_updates(
            model,
            policy,
            reference,
        )


def test_reference_updates_rejected(model):
    policy = snapshot_adapter(model, "dpo")
    reference = snapshot_adapter(model, "reference")

    model.parameters["layer.lora_A.dpo.weight"].values[0] += 0.1
    model.parameters["layer.lora_A.reference.weight"].values[0] += 0.1

    with pytest.raises(RuntimeError, match="reference adapter changed"):
        verify_training_updates(
            model,
            policy,
            reference,
        )
