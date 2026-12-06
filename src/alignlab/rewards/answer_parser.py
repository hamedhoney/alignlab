import re
from dataclasses import dataclass
from fractions import Fraction

MAX_RESPONSE_LENGTH = 32768
MAX_NUMBER_LENGTH = 128

NUMBER = re.compile(
    r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?:/[+-]?\d+(?:\.\d+)?)?"
)

LATEX_FRACTION = re.compile(r"\\(?:dfrac|tfrac|frac)\{([+-]?\d+)\}\{([+-]?\d+)\}")

FINAL_MARKER = re.compile(
    r"^\s*(?:final answer\s*:|####)\s*(.*?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class ParsedAnswer:
    """Result of deterministic answer extraction."""

    value: Fraction | None
    source: str
    valid: bool
    reason: str | None = None


def normalize_number(text: str) -> Fraction | None:
    """Normalize a bounded numerical expression exactly."""
    text = text.strip().replace("−", "-")

    if not text or len(text) > MAX_NUMBER_LENGTH:
        return None

    text = LATEX_FRACTION.sub(r"\1/\2", text)

    if NUMBER.fullmatch(text) is None:
        return None

    text = text.replace(",", "")

    try:
        if "/" in text:
            numerator, denominator = text.split("/")
            return Fraction(numerator) / Fraction(denominator)

        return Fraction(text)

    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def extract_boxed(text: str) -> list[str]:
    """Extract boxed expressions, including nested braces."""
    answers = []

    for match in re.finditer(r"\\boxed\{", text):
        start = match.end()
        depth = 1

        for index in range(start, len(text)):
            character = text[index]

            if character == "{":
                depth += 1
            elif character == "}":
                depth -= 1

            if depth == 0:
                answers.append(text[start:index])
                break
        else:
            answers.append("")

    return answers


def clean_expression(text: str) -> str:
    """Remove supported mathematical delimiters."""
    text = text.strip()

    if text.startswith("$") and text.endswith("$"):
        text = text.strip("$").strip()

    if text.startswith(r"\(") and text.endswith(r"\)"):
        text = text[2:-2].strip()

    if text.endswith("."):
        text = text[:-1].strip()

    return text


def parse_answer(text: str) -> ParsedAnswer:
    """Extract an unambiguous numerical final answer."""
    if not isinstance(text, str):
        return ParsedAnswer(None, "none", False, "invalid_type")

    if len(text) > MAX_RESPONSE_LENGTH:
        return ParsedAnswer(None, "none", False, "response_too_long")

    text = text.strip()

    if not text:
        return ParsedAnswer(None, "none", False, "empty_response")

    markers = FINAL_MARKER.findall(text)
    boxed = extract_boxed(text)

    candidates = []

    for marker in markers:
        nested = extract_boxed(marker)

        if nested:
            candidates.extend(nested)
        else:
            candidates.append(marker)

    candidates.extend(boxed)

    if candidates:
        source = "explicit"
    else:
        candidates = [text]
        source = "standalone"

    values = [normalize_number(clean_expression(candidate)) for candidate in candidates]

    if any(value is None for value in values):
        return ParsedAnswer(
            None,
            source,
            False,
            "unparseable_answer",
        )

    if len(set(values)) != 1:
        return ParsedAnswer(
            None,
            source,
            False,
            "conflicting_answers",
        )

    return ParsedAnswer(values[0], source, True)
