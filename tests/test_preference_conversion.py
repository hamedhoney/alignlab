"""Regression tests for strict preference eligibility."""

from copy import deepcopy

import pytest

from alignlab.data.preference_conversion import convert


def pair():
    prompt = {"role": "user", "content": "Question"}
    return {
        "chosen": [prompt, {"role": "assistant", "content": "Good"}],
        "rejected": [deepcopy(prompt), {"role": "assistant", "content": "Bad"}],
    }


def test_valid_pair():
    row = pair()
    result = convert(row)
    assert result["valid"]
    assert result["prompt"] == row["chosen"][:-1]
    assert result["chosen"] == row["chosen"][-1:]


@pytest.mark.parametrize("case", ["empty", "same", "prefix", "role", "history"])
def test_invalid_pair(case):
    row = pair()
    if case == "empty":
        row["chosen"][-1]["content"] = ""
    elif case == "same":
        row["rejected"][-1]["content"] = "Good"
    elif case == "prefix":
        row["rejected"][0]["content"] = "Different"
    elif case == "role":
        row["chosen"][-1]["role"] = "user"
    else:
        for side in ("chosen", "rejected"):
            row[side].insert(0, {"role": "assistant", "content": "History"})
    assert not convert(row)["valid"]
