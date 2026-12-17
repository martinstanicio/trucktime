"""Dataset filename parsing, temporal session splitting, and threshold calibration."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import structlog

logger = structlog.get_logger(__name__)

NONE_CLASS = "NONE"

_VALID_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
_NONE_STEM_RE = re.compile(r"^(\d{14})$")
_PLATE_STEM_RE = re.compile(r"^(\d{14})-([A-Za-z0-9]{1,7})$")


@dataclass(frozen=True)
class DatasetSample:
    """Single labeled image parsed from a flat timestamp-named directory."""

    path: Path
    label: str
    timestamp: datetime


def _parse_timestamp(raw_ts: str) -> datetime | None:
    try:
        return datetime.strptime(raw_ts, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def parse_dataset_dir(
    data_dir: str | Path,
    include_plates: Collection[str] | None = None,
) -> list[DatasetSample]:
    """Scan a flat folder of `YYYYMMDDHHMMSS[-PATENTE].jpg` images into labeled samples."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    allowed = (
        {plate.strip().upper() for plate in include_plates if plate.strip()}
        if include_plates is not None
        else None
    )

    samples: list[DatasetSample] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.suffix.lower() not in _VALID_SUFFIXES:
            continue

        stem = entry.stem
        plate_match = _PLATE_STEM_RE.match(stem)
        if plate_match:
            ts = _parse_timestamp(plate_match.group(1))
            if ts is None:
                logger.warning("dataset_invalid_timestamp", filename=entry.name)
                continue
            plate = plate_match.group(2).upper()
            if allowed is not None and plate not in allowed:
                continue
            samples.append(DatasetSample(path=entry, label=plate, timestamp=ts))
            continue

        none_match = _NONE_STEM_RE.match(stem)
        if none_match:
            ts = _parse_timestamp(none_match.group(1))
            if ts is None:
                logger.warning("dataset_invalid_timestamp", filename=entry.name)
                continue
            samples.append(DatasetSample(path=entry, label=NONE_CLASS, timestamp=ts))
            continue

        logger.warning("dataset_unrecognized_filename", filename=entry.name)

    return samples


def _group_into_sessions(
    class_samples: Sequence[DatasetSample],
    session_gap_minutes: int,
) -> list[list[DatasetSample]]:
    ordered = sorted(class_samples, key=lambda s: (s.timestamp, s.path.name))
    if not ordered:
        return []
    gap = timedelta(minutes=session_gap_minutes)
    sessions: list[list[DatasetSample]] = [[ordered[0]]]
    for sample in ordered[1:]:
        if sample.timestamp - sessions[-1][-1].timestamp > gap:
            sessions.append([sample])
        else:
            sessions[-1].append(sample)
    return sessions


def split_by_sessions(
    samples: Sequence[DatasetSample],
    val_ratio: float = 0.2,
    session_gap_minutes: int = 30,
    seed: int = 42,
) -> tuple[list[DatasetSample], list[DatasetSample]]:
    """Split samples into train/val keeping temporal sessions intact per class."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must be strictly between 0.0 and 1.0")
    if session_gap_minutes < 0:
        raise ValueError("session_gap_minutes must be >= 0")

    by_class: dict[str, list[DatasetSample]] = defaultdict(list)
    for sample in samples:
        by_class[sample.label].append(sample)

    rng = random.Random(seed)
    train_samples: list[DatasetSample] = []
    val_samples: list[DatasetSample] = []

    for label in sorted(by_class):
        class_samples = by_class[label]
        sessions = _group_into_sessions(class_samples, session_gap_minutes)

        if len(sessions) == 1:
            ordered = sessions[0]
            if len(ordered) == 1:
                train_samples.extend(ordered)
            else:
                val_count = max(1, min(len(ordered) - 1, round(len(ordered) * val_ratio)))
                train_samples.extend(ordered[:-val_count])
                val_samples.extend(ordered[-val_count:])
            continue

        shuffled_indices = list(range(len(sessions)))
        rng.shuffle(shuffled_indices)
        target_val = max(1, round(len(class_samples) * val_ratio))
        max_val = max(target_val, len(class_samples) // 2)

        val_indices: set[int] = set()
        val_total = 0
        for idx in shuffled_indices:
            if len(val_indices) >= len(sessions) - 1:
                break
            session_len = len(sessions[idx])
            if val_total + session_len > max_val:
                continue
            val_indices.add(idx)
            val_total += session_len
            if val_total >= target_val:
                break

        if not val_indices:
            smallest_idx = min(shuffled_indices, key=lambda idx: len(sessions[idx]))
            val_indices.add(smallest_idx)

        for idx, session in enumerate(sessions):
            if idx in val_indices:
                val_samples.extend(session)
            else:
                train_samples.extend(session)

    return train_samples, val_samples


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1_scores: list[float] = []
    for cls in range(num_classes):
        tp = int(np.sum((y_true == cls) & (y_pred == cls)))
        fp = int(np.sum((y_true != cls) & (y_pred == cls)))
        fn = int(np.sum((y_true == cls) & (y_pred != cls)))
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1_scores)) if f1_scores else 0.0


def calibrate_threshold(
    probs: np.ndarray,
    y_true: np.ndarray,
    none_index: int,
    fallback: float = 0.75,
) -> float:
    """Sweep confidence thresholds on validation probabilities to maximize macro-F1."""
    if probs.size == 0 or y_true.size == 0:
        return fallback

    num_classes = int(probs.shape[1])
    raw_preds = np.argmax(probs, axis=1)
    max_probs = np.max(probs, axis=1)

    candidates = [round(0.50 + 0.05 * step, 2) for step in range(10)]  # 0.50 .. 0.95
    best_score = -1.0
    best_thresholds: list[float] = []

    for thr in candidates:
        adjusted = np.where((raw_preds != none_index) & (max_probs < thr), none_index, raw_preds)
        score = _macro_f1(y_true, adjusted, num_classes)
        if score > best_score + 1e-9:
            best_score = score
            best_thresholds = [thr]
        elif abs(score - best_score) <= 1e-9:
            best_thresholds.append(thr)

    if not best_thresholds:
        return fallback
    if fallback in best_thresholds:
        return fallback
    return float(min(best_thresholds, key=lambda t: abs(t - fallback)))
