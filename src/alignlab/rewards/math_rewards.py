import math
from dataclasses import dataclass
from statistics import mean, pstdev

from alignlab.rewards.answer_parser import parse_answer


@dataclass(frozen=True)
class RewardResult:
    """Auditable reward calculation."""

    reward: float
    correct: bool
    parseable: bool
    extraction_source: str
    reason: str | None


def score_completion(
    completion: str,
    expected_answer: str,
) -> RewardResult:
    """Score one completion against a verified numerical answer."""
    expected = parse_answer(expected_answer)

    if not expected.valid:
        raise ValueError("Invalid ground-truth answer")

    actual = parse_answer(completion)

    if not actual.valid:
        return RewardResult(
            reward=0.0,
            correct=False,
            parseable=False,
            extraction_source=actual.source,
            reason=actual.reason,
        )

    correct = actual.value == expected.value

    return RewardResult(
        reward=float(correct),
        correct=correct,
        parseable=True,
        extraction_source=actual.source,
        reason=None if correct else "incorrect_answer",
    )


def completion_text(completion) -> str:
    """Extract text from supported TRL completion formats."""
    if isinstance(completion, str):
        return completion

    if isinstance(completion, list) and len(completion) == 1:
        message = completion[0]

        if isinstance(message, dict):
            content = message.get("content")

            if message.get("role") == "assistant" and isinstance(content, str):
                return content

    raise ValueError("Unsupported completion format")


def correctness_reward(
    completions,
    answer,
    **kwargs,
) -> list[float]:
    """TRL-compatible mathematical correctness reward."""
    if len(completions) != len(answer):
        raise ValueError("Completion and answer counts differ")

    return [
        score_completion(
            completion_text(completion),
            expected,
        ).reward
        for completion, expected in zip(
            completions,
            answer,
            strict=True,
        )
    ]


def group_diagnostics(
    rewards: list[float],
    epsilon: float = 1e-8,
) -> dict:
    """Summarize group-relative reward behavior."""
    if len(rewards) < 2:
        raise ValueError("A reward group requires at least two samples")

    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid epsilon")

    if any(not math.isfinite(reward) or not 0 <= reward <= 1 for reward in rewards):
        raise ValueError("Rewards must be finite and between zero and one")

    average = mean(rewards)
    deviation = pstdev(rewards)

    zero_variance = deviation == 0.0

    advantages = (
        [0.0] * len(rewards)
        if zero_variance
        else [(reward - average) / (deviation + epsilon) for reward in rewards]
    )

    return {
        "group_size": len(rewards),
        "mean_reward": average,
        "reward_std": deviation,
        "zero_variance": zero_variance,
        "all_correct": all(reward == 1.0 for reward in rewards),
        "all_incorrect": all(reward == 0.0 for reward in rewards),
        "diagnostic_advantages": advantages,
    }


def summarize_groups(
    rewards: list[float],
    group_size: int,
) -> dict:
    """Summarize consecutive groups of generated completions."""
    if group_size < 2:
        raise ValueError("Group size must be at least two")

    if not rewards or len(rewards) % group_size:
        raise ValueError("Incomplete reward groups")

    groups = [
        group_diagnostics(rewards[index : index + group_size])
        for index in range(0, len(rewards), group_size)
    ]

    return {
        "num_groups": len(groups),
        "num_completions": len(rewards),
        "group_size": group_size,
        "mean_reward": mean(rewards),
        "mean_group_reward_std": mean(group["reward_std"] for group in groups),
        "zero_variance_group_rate": mean(group["zero_variance"] for group in groups),
        "all_correct_group_rate": mean(group["all_correct"] for group in groups),
        "all_incorrect_group_rate": mean(group["all_incorrect"] for group in groups),
        "groups": groups,
    }
