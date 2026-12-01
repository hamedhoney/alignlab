import hashlib
import math
from typing import Any


def adapter_parameters(
    model: Any,
    adapter_name: str,
) -> dict:
    """Collect parameters belonging to a named LoRA adapter."""
    marker = f".{adapter_name}."

    parameters = {
        name.replace(marker, ".ADAPTER."): parameter
        for name, parameter in model.named_parameters()
        if marker in name
    }

    if not parameters:
        raise RuntimeError(f"No parameters found for adapter: {adapter_name}")

    return parameters


def tensor_fingerprint(parameters: dict) -> str:
    """Fingerprint adapter parameter names, shapes, and values."""
    digest = hashlib.sha256()

    for name, parameter in sorted(parameters.items()):
        tensor = parameter.detach().float().cpu().contiguous()

        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())

    return digest.hexdigest()


def snapshot_adapter(
    model: Any,
    adapter_name: str,
) -> dict:
    """Capture a CPU snapshot for weight-update diagnostics."""
    return {
        name: parameter.detach().float().cpu().clone()
        for name, parameter in adapter_parameters(
            model,
            adapter_name,
        ).items()
    }


def verify_initialization(
    model: Any,
    policy_name: str = "dpo",
    reference_name: str = "reference",
) -> dict:
    """Verify that policy and reference start identically."""
    policy = adapter_parameters(model, policy_name)
    reference = adapter_parameters(model, reference_name)

    if policy.keys() != reference.keys():
        raise RuntimeError("Policy and reference parameter structures differ")

    maximum_difference = 0.0

    for name in policy:
        first = policy[name].detach().float()
        second = reference[name].detach().float()

        if first.shape != second.shape:
            raise RuntimeError(f"Adapter shape mismatch: {name}")

        if policy[name] is reference[name]:
            raise RuntimeError(f"Policy and reference share a parameter: {name}")

        difference = (first - second).abs().max().item()

        if not math.isfinite(difference):
            raise RuntimeError(f"Nonfinite initialization difference: {name}")

        maximum_difference = max(
            maximum_difference,
            difference,
        )

    if maximum_difference != 0:
        raise RuntimeError("Policy and reference do not start identically")

    return {
        "policy_fingerprint": tensor_fingerprint(policy),
        "reference_fingerprint": tensor_fingerprint(reference),
        "parameter_tensors": len(policy),
        "parameter_count": sum(parameter.numel() for parameter in policy.values()),
        "maximum_initial_difference": maximum_difference,
        "passed": True,
    }


def verify_trainability(
    model: Any,
    policy_name: str = "dpo",
    reference_name: str = "reference",
) -> dict:
    """Ensure that only policy adapter parameters are trainable."""
    policy = adapter_parameters(model, policy_name)
    reference = adapter_parameters(model, reference_name)

    policy_ids = {id(parameter) for parameter in policy.values()}

    trainable = {
        name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad
    }

    if not trainable:
        raise RuntimeError("No trainable parameters")

    unexpected = [name for name, parameter in trainable.items() if id(parameter) not in policy_ids]

    if unexpected:
        raise RuntimeError(f"Unexpected trainable parameters: {unexpected}")

    if any(parameter.requires_grad for parameter in reference.values()):
        raise RuntimeError("Reference adapter is not frozen")

    if any(not parameter.requires_grad for parameter in policy.values()):
        raise RuntimeError("Some policy adapter parameters are frozen")

    return {
        "trainable_tensors": len(trainable),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable.values()),
        "reference_trainable_parameters": 0,
        "unexpected_trainable_parameters": unexpected,
        "passed": True,
    }


def verify_optimizer(
    model: Any,
    optimizer: Any,
    policy_name: str = "dpo",
) -> dict:
    """Verify optimizer membership against the policy adapter."""
    policy = adapter_parameters(model, policy_name)

    expected = {id(parameter) for parameter in policy.values() if parameter.requires_grad}

    actual = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}

    if not expected:
        raise RuntimeError("No trainable policy parameters")

    if actual != expected:
        raise RuntimeError(
            "Optimizer parameter mismatch: "
            f"missing={len(expected - actual)}, "
            f"unexpected={len(actual - expected)}"
        )

    return {
        "optimizer_tensors": len(actual),
        "expected_tensors": len(expected),
        "parameter_groups": len(optimizer.param_groups),
        "passed": True,
    }


def gradient_statistics(
    model: Any,
    policy_name: str = "dpo",
) -> dict:
    """Inspect policy gradients before an optimizer step."""
    parameters = adapter_parameters(
        model,
        policy_name,
    )

    squared_norm = 0.0
    maximum_gradient = 0.0

    gradient_tensors = 0
    nonzero_tensors = 0
    missing_tensors = 0
    nonfinite_tensors = 0

    for parameter in parameters.values():
        if parameter.grad is None:
            missing_tensors += 1
            continue

        gradient = parameter.grad.detach().float()

        gradient_tensors += 1

        if not gradient.isfinite().all().item():
            nonfinite_tensors += 1
            continue

        norm = gradient.norm().item()

        squared_norm += norm**2

        maximum_gradient = max(
            maximum_gradient,
            gradient.abs().max().item(),
        )

        if norm > 0:
            nonzero_tensors += 1

    global_norm = math.sqrt(squared_norm)

    return {
        "gradient_tensors": gradient_tensors,
        "nonzero_gradient_tensors": nonzero_tensors,
        "missing_gradient_tensors": missing_tensors,
        "nonfinite_gradient_tensors": nonfinite_tensors,
        "global_gradient_norm": global_norm,
        "maximum_absolute_gradient": maximum_gradient,
        "passed": (nonfinite_tensors == 0 and nonzero_tensors > 0 and math.isfinite(global_norm)),
    }


def weight_update_statistics(
    model: Any,
    initial: dict,
    adapter_name: str,
) -> dict:
    """Measure adapter parameter changes from initialization."""
    current = snapshot_adapter(
        model,
        adapter_name,
    )

    if current.keys() != initial.keys():
        raise RuntimeError("Adapter parameter structure changed")

    squared_change = 0.0
    squared_initial = 0.0
    maximum_change = 0.0
    changed_tensors = 0
    changed_elements = 0
    total_elements = 0

    for name, tensor in current.items():
        original = initial[name]

        if tensor.shape != original.shape:
            raise RuntimeError(f"Parameter shape changed: {name}")

        difference = tensor - original

        if not difference.isfinite().all().item():
            raise RuntimeError(f"Nonfinite parameter update: {name}")

        squared_change += difference.norm().item() ** 2
        squared_initial += original.norm().item() ** 2

        maximum_change = max(
            maximum_change,
            difference.abs().max().item(),
        )

        changed = (difference != 0).sum().item()

        changed_elements += changed
        total_elements += tensor.numel()

        if changed:
            changed_tensors += 1

    update_norm = math.sqrt(squared_change)
    initial_norm = math.sqrt(squared_initial)

    return {
        "adapter_name": adapter_name,
        "parameter_tensors": len(current),
        "changed_tensors": changed_tensors,
        "changed_elements": changed_elements,
        "total_elements": total_elements,
        "changed_fraction": (changed_elements / total_elements),
        "update_l2_norm": update_norm,
        "initial_l2_norm": initial_norm,
        "relative_update_norm": (update_norm / initial_norm if initial_norm > 0 else None),
        "maximum_absolute_update": maximum_change,
        "initial_fingerprint": tensor_fingerprint(initial),
        "final_fingerprint": tensor_fingerprint(current),
    }


def verify_training_updates(
    model: Any,
    initial_policy: dict,
    initial_reference: dict,
) -> dict:
    """Verify policy updates and reference immutability."""
    policy = weight_update_statistics(
        model,
        initial_policy,
        "dpo",
    )

    reference = weight_update_statistics(
        model,
        initial_reference,
        "reference",
    )

    if policy["changed_elements"] == 0:
        raise RuntimeError("DPO policy did not change during training")

    if reference["changed_elements"] != 0:
        raise RuntimeError("Frozen reference adapter changed during training")

    return {
        "policy": policy,
        "reference": reference,
        "policy_updated": True,
        "reference_unchanged": True,
        "passed": True,
    }
