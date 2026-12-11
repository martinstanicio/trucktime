"""Argentine license plate normalization and OCR-aware fuzzy matching."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]")
_VALID_PLATE_RE = re.compile(r"^(?:[A-Z]{2}\d{3}[A-Z]{2}|[A-Z]{3}\d{3})$")

_MERCOSUR_PATTERN = ("L", "L", "D", "D", "D", "L", "L")
_LEGACY_PATTERN = ("L", "L", "L", "D", "D", "D")

DIGIT_TO_LETTER: dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
}

LETTER_TO_DIGIT: dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "A": "4",
    "S": "5",
    "G": "6",
    "T": "7",
    "B": "8",
}

_OCR_CONFUSION_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset(pair)
    for pair in (
        ("3", "8"),
        ("5", "6"),
        ("6", "8"),
        ("1", "7"),
        ("0", "8"),
        ("2", "7"),
        ("O", "Q"),
        ("C", "G"),
        ("I", "L"),
        ("U", "V"),
        ("E", "F"),
        ("M", "N"),
        ("P", "R"),
    )
)


@dataclass(frozen=True)
class PlateValidationResult:
    """Result of validating and optionally fuzzy-matching a plate read."""

    plate: str | None
    is_high_confidence: bool
    used_fuzzy_match: bool


_REJECTED_RESULT = PlateValidationResult(
    plate=None, is_high_confidence=False, used_fuzzy_match=False
)


def strip_trailer_prefix(raw_text: str) -> str:
    """Normalize text to uppercase alphanumeric and strip the Argentine 101 trailer prefix."""
    cleaned = _NON_ALNUM_RE.sub("", raw_text.upper())
    if len(cleaned) in (9, 10):
        prefix_digits = "".join(LETTER_TO_DIGIT.get(ch, ch) for ch in cleaned[:3])
        if prefix_digits == "101":
            return cleaned[3:]
    return cleaned


def normalize_argentine_plate(raw_text: str) -> str | None:
    """Normalize and validate an Argentine Mercosur (AA000AA) or legacy (AAA000) plate."""
    cleaned = strip_trailer_prefix(raw_text)
    if len(cleaned) == 7:
        pattern = _MERCOSUR_PATTERN
    elif len(cleaned) == 6:
        pattern = _LEGACY_PATTERN
    else:
        return None

    coerced: list[str] = []
    for ch, expected in zip(cleaned, pattern, strict=True):
        if expected == "L":
            coerced.append(DIGIT_TO_LETTER.get(ch, ch))
        else:
            coerced.append(LETTER_TO_DIGIT.get(ch, ch))

    candidate = "".join(coerced)
    if _VALID_PLATE_RE.match(candidate):
        return candidate
    return None


def _substitution_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if frozenset((a, b)) in _OCR_CONFUSION_PAIRS:
        return 0.5
    return 1.0


def _ocr_damerau_levenshtein(source: str, target: str) -> float:
    """Compute OCR-weighted optimal string alignment distance between two strings."""
    rows = len(source) + 1
    cols = len(target) + 1
    dp: list[list[float]] = [[0.0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = float(i)
    for j in range(cols):
        dp[0][j] = float(j)

    for i in range(1, rows):
        for j in range(1, cols):
            sub_cost = _substitution_cost(source[i - 1], target[j - 1])
            best = min(
                dp[i - 1][j] + 1.0,
                dp[i][j - 1] + 1.0,
                dp[i - 1][j - 1] + sub_cost,
            )
            if (
                i > 1
                and j > 1
                and source[i - 1] == target[j - 2]
                and source[i - 2] == target[j - 1]
            ):
                best = min(best, dp[i - 2][j - 2] + 1.0)
            dp[i][j] = best

    return dp[-1][-1]


def resolve_plate(
    raw_text: str,
    confidence: float,
    known_plates: Sequence[str],
    high_conf: float = 0.85,
    medium_conf: float = 0.55,
    max_distance: int = 1,
) -> PlateValidationResult:
    """Resolve an OCR reading into a validated plate using confidence tiers and fuzzy matching."""
    normalized = normalize_argentine_plate(raw_text)
    if normalized is None:
        return _REJECTED_RESULT

    if confidence >= high_conf:
        return PlateValidationResult(
            plate=normalized, is_high_confidence=True, used_fuzzy_match=False
        )

    if confidence < medium_conf:
        return _REJECTED_RESULT

    unique_known = list(
        dict.fromkeys(plate.strip().upper() for plate in known_plates if plate.strip())
    )
    if normalized in unique_known:
        return PlateValidationResult(
            plate=normalized, is_high_confidence=False, used_fuzzy_match=False
        )

    matches: list[tuple[float, str]] = []
    max_dist_float = float(max_distance)
    for candidate in unique_known:
        if len(candidate) != len(normalized):
            continue
        dist = _ocr_damerau_levenshtein(normalized, candidate)
        if dist <= max_dist_float:
            matches.append((dist, candidate))

    if not matches:
        return _REJECTED_RESULT

    min_dist = min(dist for dist, _ in matches)
    best_candidates = [candidate for dist, candidate in matches if dist == min_dist]
    if len(best_candidates) != 1:
        return _REJECTED_RESULT

    return PlateValidationResult(
        plate=best_candidates[0], is_high_confidence=False, used_fuzzy_match=True
    )
