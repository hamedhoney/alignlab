"""CPU regression tests for reasoning baseline collection."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_grpo_baseline import holm, mcnemar, statistics, verify_rows  # noqa: E402


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_mcnemar():
    assert mcnemar(np.ones(5), np.zeros(5)) == 0.0625
    assert mcnemar(np.ones(5), np.ones(5)) == 1


def test_paired_statistics():
    a = np.zeros((3, 6))
    b = np.ones((3, 6))
    result = statistics({"a": a, "b": b})
    assert result["pairs"][0]["differences"]["sampled_pass1"]["ci95"] == [1, 1]


def test_reward_verification():
    completion = dict(
        text="Final answer: 42", reward=1, parseable=True, tokens=5, budget_reached=False, seconds=1
    )
    rows = [dict(record_hash="a", completions=[dict(completion) for _ in range(5)])]
    records = [dict(record_hash="a", answer="42")]
    assert verify_rows(rows, records)[0, 0] == 1
    rows[0]["completions"][0]["reward"] = 0
    with pytest.raises(ValueError, match="Reward mismatch"):
        verify_rows(rows, records)
