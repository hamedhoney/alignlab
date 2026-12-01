import math
from typing import Any


def verify_reference_configuration(trainer: Any) -> dict:
    """Validate the expected shared-model reference configuration."""
    args = trainer.args

    policy = getattr(args, "model_adapter_name", None)
    reference = getattr(args, "ref_adapter_name", None)

    if policy != "dpo":
        raise RuntimeError("Unexpected policy adapter")

    if reference != "reference":
        raise RuntimeError("Unexpected reference adapter")

    if getattr(trainer, "ref_model", None) is not None:
        raise RuntimeError("Expected a shared-model reference adapter")

    if not callable(getattr(trainer, "null_ref_context", None)):
        raise RuntimeError("TRL reference context is unavailable")

    return {
        "policy_adapter": policy,
        "reference_adapter": reference,
        "shared_base_model": True,
        "passed": True,
    }


def active_adapters(model: Any) -> list[str]:
    """Normalize PEFT active adapter names."""
    active = model.active_adapters

    if isinstance(active, str):
        return [active]

    return list(active)


def verify_reference_switching(
    trainer: Any,
    model: Any,
) -> dict:
    """Verify that TRL activates and restores the expected adapters."""
    model.set_adapter("dpo")

    before = active_adapters(model)

    with trainer.null_ref_context():
        during = active_adapters(model)

    after = active_adapters(model)

    if before != ["dpo"]:
        raise RuntimeError("DPO policy was not initially active")

    if during != ["reference"]:
        raise RuntimeError("TRL activated the wrong reference adapter")

    if after != ["dpo"]:
        raise RuntimeError("TRL did not restore the policy adapter")

    return {
        "before": before,
        "during_reference": during,
        "after": after,
        "passed": True,
    }


def verify_reference_behavior(
    trainer: Any,
    model: Any,
    tokenizer: Any,
    prompt: str = "Explain why the sky appears blue.",
    tolerance: float = 0.02,
) -> dict:
    """Compare initial policy and reference logits."""
    import torch

    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid comparison tolerance")

    was_training = model.training
    model.eval()
    model.set_adapter("dpo")

    device = model.get_input_embeddings().weight.device

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    )

    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}

    try:
        with torch.inference_mode():
            policy_logits = (
                model(
                    **inputs,
                    use_cache=False,
                )
                .logits[:, -1, :]
                .float()
            )

            with trainer.null_ref_context():
                reference_logits = (
                    model(
                        **inputs,
                        use_cache=False,
                    )
                    .logits[:, -1, :]
                    .float()
                )

        difference = policy_logits - reference_logits

        if not difference.isfinite().all().item():
            raise RuntimeError("Nonfinite policy/reference logits")

        maximum = difference.abs().max().item()
        average = difference.abs().mean().item()

        if maximum > tolerance:
            raise RuntimeError(f"Initial policy and reference logits differ: {maximum:.6f}")

        return {
            "probe": prompt,
            "maximum_absolute_logit_difference": maximum,
            "mean_absolute_logit_difference": average,
            "tolerance": tolerance,
            "passed": True,
        }

    finally:
        model.set_adapter("dpo")
        model.train(was_training)
