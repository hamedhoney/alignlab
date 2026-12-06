import pytest

from alignlab.rewards.math_rewards_v2 import score_completion_v2


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("**Final answer: 6**", "6"),
        ("Final answer: 12 hours", "12"),
        ("Final answer: 10%", "10"),
        ("Final answer: €1875", "1875"),
        ("Final answer: $29.00", "29"),
        ("Therefore, final answer: 72", "72"),
        ("Final answer: 1/2", "0.5"),
        (r"\boxed{42}", "42"),
    ],
)
def test_correct(text, answer):
    assert score_completion_v2(text, answer).reward == 1


@pytest.mark.parametrize(
    "text",
    [
        "Final answer: 42 or 43",
        "Final answer: 42 + 1",
        "Final answer: 42\nFinal answer: 43",
        r"\boxed{42}\boxed{43}",
        "Final answer: 42 unknown",
        "Final answer: 42 hours or 43",
        "Final answer: 1/0",
        "The problem mentions 42.",
    ],
)
def test_reject(text):
    assert score_completion_v2(text, "42").reward == 0


def test_percentage_not_fraction():
    assert score_completion_v2("Final answer: 10%", "0.1").reward == 0
