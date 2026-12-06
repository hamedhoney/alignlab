import pytest

from alignlab.rewards.math_rewards import (
    correctness_reward,
    group_diagnostics,
    score_completion,
    summarize_groups,
)


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        ("42", "42"),
        ("42.0", "42"),
        ("1/2", "0.5"),
        (r"\boxed{42}", "42"),
        ("Final answer: 42", "42"),
        ("#### 1,250", "1250"),
    ],
)
def test_correct_reward(completion, expected):
    result = score_completion(completion, expected)

    assert result.reward == 1.0
    assert result.correct
    assert result.parseable


@pytest.mark.parametrize(
    "completion",
    [
        "43",
        "I don't know",
        "Final answer: 42 or 43",
        "#### 42\n#### 43",
        r"\boxed{42}\boxed{43}",
        "The problem mentions 42.",
    ],
)
def test_incorrect_reward(completion):
    result = score_completion(completion, "42")

    assert result.reward == 0.0
    assert not result.correct


def test_invalid_ground_truth():
    with pytest.raises(ValueError, match="ground-truth"):
        score_completion("42", "unknown")


def test_trl_string_completions():
    rewards = correctness_reward(
        completions=["42", "43", "42.0"],
        answer=["42", "42", "42"],
    )

    assert rewards == [1.0, 0.0, 1.0]


def test_trl_conversational_completions():
    rewards = correctness_reward(
        completions=[
            [{"role": "assistant", "content": "42"}],
            [{"role": "assistant", "content": "43"}],
        ],
        answer=["42", "42"],
    )

    assert rewards == [1.0, 0.0]


def test_mismatched_completion_count():
    with pytest.raises(ValueError, match="counts"):
        correctness_reward(
            completions=["42", "43"],
            answer=["42"],
        )


def test_unsupported_completion():
    with pytest.raises(ValueError, match="format"):
        correctness_reward(
            completions=[{"unexpected": "42"}],
            answer=["42"],
        )


def test_mixed_reward_group():
    result = group_diagnostics([1.0, 0.0, 1.0, 0.0])

    assert result["mean_reward"] == 0.5
    assert result["reward_std"] == 0.5
    assert not result["zero_variance"]
    assert sum(result["diagnostic_advantages"]) == pytest.approx(0)


@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_zero_variance_group(reward):
    result = group_diagnostics([reward] * 4)

    assert result["zero_variance"]
    assert result["diagnostic_advantages"] == [0.0] * 4


@pytest.mark.parametrize(
    "rewards",
    [
        [],
        [1.0],
        [float("nan"), 1.0],
        [float("inf"), 0.0],
        [-1.0, 1.0],
        [2.0, 0.0],
    ],
)
def test_invalid_group(rewards):
    with pytest.raises(ValueError):
        group_diagnostics(rewards)


def test_group_summary():
    result = summarize_groups(
        [
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        group_size=4,
    )

    assert result["num_groups"] == 3
    assert result["num_completions"] == 12
    assert result["mean_reward"] == 0.5
    assert result["zero_variance_group_rate"] == pytest.approx(2 / 3)
    assert result["all_correct_group_rate"] == pytest.approx(1 / 3)
    assert result["all_incorrect_group_rate"] == pytest.approx(1 / 3)


def test_incomplete_group_rejected():
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_groups([1.0, 0.0, 1.0], group_size=4)
