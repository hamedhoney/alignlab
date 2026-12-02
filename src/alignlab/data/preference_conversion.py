"""Shared strict preference conversion for frozen DPO experiments."""


def convert(row):
    chosen, rejected = row["chosen"], row["rejected"]
    if not isinstance(chosen, list) or not isinstance(rejected, list):
        return {"prompt": [], "chosen": [], "rejected": [], "valid": False}
    # Require the same non-assistant conversation prefix on both sides.
    chosen_prefix = chosen[:-1]
    rejected_prefix = rejected[:-1]
    valid = (
        bool(chosen_prefix)
        and chosen_prefix == rejected_prefix
        and all(isinstance(m, dict) and m.get("role") != "assistant" for m in chosen_prefix)
        and isinstance(chosen[-1], dict)
        and isinstance(rejected[-1], dict)
        and chosen[-1].get("role") == "assistant"
        and rejected[-1].get("role") == "assistant"
        and bool(chosen[-1].get("content"))
        and bool(rejected[-1].get("content"))
        and chosen[-1]["content"] != rejected[-1]["content"]
    )
    return {
        "prompt": chosen_prefix if valid else [],
        "chosen": [chosen[-1]] if valid else [],
        "rejected": [rejected[-1]] if valid else [],
        "valid": bool(valid),
    }
