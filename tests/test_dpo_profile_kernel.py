"""Regression tests for historical Kaggle kernel identity."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_dpo_profile import (  # noqa: E402
    CANONICAL_KERNEL,
    LEGACY_KERNEL,
    LEGACY_RUN,
    resolve_kernel,
)


def test_historical_alias():
    assert resolve_kernel(LEGACY_RUN, LEGACY_KERNEL) == CANONICAL_KERNEL


def test_canonical():
    assert resolve_kernel("new-run", CANONICAL_KERNEL) == CANONICAL_KERNEL


@pytest.mark.parametrize("run,kernel", [("new-run", LEGACY_KERNEL), (LEGACY_RUN, "other/kernel")])
def test_reject_unknown_alias(run, kernel):
    with pytest.raises(ValueError, match="Unexpected recorded kernel"):
        resolve_kernel(run, kernel)
