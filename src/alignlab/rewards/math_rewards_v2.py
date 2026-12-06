"""Versioned GSM8K numeric correctness; no expression evaluation."""

import re

from alignlab.rewards.answer_parser import (
    MAX_RESPONSE_LENGTH,
    ParsedAnswer,
    extract_boxed,
    normalize_number,
    parse_answer,
)
from alignlab.rewards.math_rewards import RewardResult, completion_text

MARKER = re.compile(r"\bfinal answer\s*[:]|####", re.IGNORECASE)
UNITS = re.compile(
    r"\s+(?:hours?|minutes?|seconds?|days?|weeks?|months?|years?|"
    r"dollars?|euros?|cents?|miles?|kilometers?|meters?|feet|inches|"
    r"pounds?|kilograms?|grams?|liters?|gallons?|people|children|"
    r"students?|items?|apples?|books?|percent)$",
    re.IGNORECASE,
)


def candidate_value(text):
    """Accept only a bounded numeric answer with known decoration."""
    text = text.strip().strip("*").strip().removesuffix(".").strip()
    text = text.strip("*").strip()
    if text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    if text.startswith(r"\(") and text.endswith(r"\)"):
        text = text[2:-2].strip()
    text = UNITS.sub("", text).strip()
    text = text.removesuffix(r"\%").removesuffix("%").strip()
    text = re.sub(r"^([+-]?)[$€£]\s*", r"\1", text)
    if text.startswith(r"\boxed{") and text.endswith("}"):
        text = text[7:-1]
    return normalize_number(text)


def parse_answer_v2(text):
    """Require agreement between all explicit answer candidates."""
    if not isinstance(text, str) or len(text) > MAX_RESPONSE_LENGTH:
        return ParsedAnswer(None, "none", False, "invalid_response")
    markers = list(MARKER.finditer(text))
    candidates = []
    for i, marker in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        tail = text[marker.end() : end].splitlines()
        candidates.append(tail[0] if tail else "")
    candidates.extend(extract_boxed(text))
    source = "explicit" if candidates else "standalone"
    values = [candidate_value(c) for c in candidates or [text]]
    if any(v is None for v in values):
        return ParsedAnswer(None, source, False, "unparseable_answer")
    if len(set(values)) != 1:
        return ParsedAnswer(None, source, False, "conflicting_answers")
    return ParsedAnswer(values[0], source, True)


def score_completion_v2(completion, expected_answer):
    """Score against a canonical GSM8K numeric ground truth."""
    expected = parse_answer(expected_answer)
    if not expected.valid:
        raise ValueError("Invalid ground-truth answer")
    actual = parse_answer_v2(completion)
    correct = actual.valid and actual.value == expected.value
    reason = actual.reason if not actual.valid else None if correct else "incorrect_answer"
    return RewardResult(float(correct), correct, actual.valid, actual.source, reason)


def correctness_reward_v2(completions, answer, **kwargs):
    """TRL-compatible versioned reward."""
    return [
        score_completion_v2(completion_text(c), a).reward
        for c, a in zip(completions, answer, strict=True)
    ]
