from fractions import Fraction

import pytest

from alignlab.rewards.answer_parser import (
    normalize_number,
    parse_answer,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("42", Fraction(42)),
        ("42.0", Fraction(42)),
        ("-42", Fraction(-42)),
        ("+42", Fraction(42)),
        ("−42", Fraction(-42)),
        ("1,250", Fraction(1250)),
        ("0.5", Fraction(1, 2)),
        ("1/2", Fraction(1, 2)),
        ("-7/2", Fraction(-7, 2)),
        ("2/4", Fraction(1, 2)),
        ("0.125", Fraction(1, 8)),
        (r"\frac{1}{2}", Fraction(1, 2)),
        (r"\dfrac{3}{4}", Fraction(3, 4)),
        ("1.5/3", Fraction(1, 2)),
    ],
)
def test_normalization(text, expected):
    assert normalize_number(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "NaN",
        "Infinity",
        "1/0",
        "0/0",
        "12,34",
        "2+2",
        "42 apples",
        "1e1000",
        "__import__('os')",
        "9" * 129,
    ],
)
def test_invalid_numbers(text):
    assert normalize_number(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("42", Fraction(42)),
        ("Final answer: 42", Fraction(42)),
        ("#### 42", Fraction(42)),
        (r"\boxed{42}", Fraction(42)),
        (r"\boxed{\frac{1}{2}}", Fraction(1, 2)),
        ("Reasoning\nFinal answer: 42", Fraction(42)),
        ("Final answer: $42$", Fraction(42)),
        ("Final answer: 42.", Fraction(42)),
        (
            "Final answer: 42\n#### 42.0",
            Fraction(42),
        ),
        (
            r"Final answer: \boxed{42}",
            Fraction(42),
        ),
    ],
)
def test_valid_answers(text, expected):
    result = parse_answer(text)

    assert result.valid
    assert result.value == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "I do not know",
        "The answer might be 42 or 43",
        "Final answer: 42 or 43",
        "Final answer: 42\nFinal answer: 43",
        "#### 42\n#### 43",
        r"\boxed{42}\boxed{43}",
        r"\boxed{42",
        r"\boxed{1/0}",
        "x" * 32769,
    ],
)
def test_invalid_answers(text):
    result = parse_answer(text)

    assert not result.valid
    assert result.value is None


def test_conflicting_markers():
    result = parse_answer("Final answer: 42\n#### 43")

    assert not result.valid
    assert result.reason == "conflicting_answers"


def test_reasoning_numbers_not_rewarded():
    result = parse_answer("First calculate 42, then consider 43.")

    assert not result.valid


def test_invalid_type():
    result = parse_answer(None)

    assert not result.valid
    assert result.reason == "invalid_type"
