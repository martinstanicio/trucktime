"""Dataset filename parsing, temporal session splitting, and threshold calibration."""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter, defaultdict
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


@dataclass(frozen=True)
class AuditReport:
    """Summary of dataset hygiene checks before training."""

    total_image_files: int
    parsed_samples: int
    class_counts: dict[str, int]
    class_day_night: dict[str, tuple[int, int]]
    class_sessions: dict[str, int]
    unrecognized_files: list[str]
    invalid_plate_files: list[tuple[str, str]]
    sandwiched_none_files: list[tuple[str, str]]
    missing_valid_plates: list[str]


def _is_night(ts: datetime) -> bool:
    return ts.hour >= 20 or ts.hour < 7


def audit_dataset(
    data_dir: str | Path,
    valid_plates: Collection[str] | None = None,
    session_gap_minutes: int = 30,
) -> AuditReport:
    """Inspect a flat dataset folder for invalid labels, sandwiched NONEs, and day/night balance."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    allowed = (
        {plate.strip().upper() for plate in valid_plates if plate.strip()}
        if valid_plates is not None
        else None
    )

    total_image_files = 0
    unrecognized_files: list[str] = []
    invalid_plate_files: list[tuple[str, str]] = []
    ordered_entries: list[DatasetSample] = []

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.suffix.lower() not in _VALID_SUFFIXES:
            continue
        total_image_files += 1
        stem = entry.stem
        plate_match = _PLATE_STEM_RE.match(stem)
        if plate_match:
            ts = _parse_timestamp(plate_match.group(1))
            if ts is None:
                unrecognized_files.append(entry.name)
                continue
            plate = plate_match.group(2).upper()
            if allowed is not None and plate not in allowed:
                invalid_plate_files.append((entry.name, plate))
            ordered_entries.append(DatasetSample(path=entry, label=plate, timestamp=ts))
            continue

        none_match = _NONE_STEM_RE.match(stem)
        if none_match:
            ts = _parse_timestamp(none_match.group(1))
            if ts is None:
                unrecognized_files.append(entry.name)
                continue
            ordered_entries.append(DatasetSample(path=entry, label=NONE_CLASS, timestamp=ts))
            continue

        unrecognized_files.append(entry.name)

    ordered_entries.sort(key=lambda s: (s.timestamp, s.path.name))
    sandwiched_none_files: list[tuple[str, str]] = []
    for idx, sample in enumerate(ordered_entries):
        if sample.label != NONE_CLASS:
            continue
        prev_label = ordered_entries[idx - 1].label if idx > 0 else None
        next_label = ordered_entries[idx + 1].label if idx + 1 < len(ordered_entries) else None
        if prev_label is not None and prev_label != NONE_CLASS and prev_label == next_label:
            sandwiched_none_files.append((sample.path.name, prev_label))

    valid_samples = [
        s for s in ordered_entries if s.label == NONE_CLASS or allowed is None or s.label in allowed
    ]
    counts = dict(sorted(Counter(s.label for s in valid_samples).items()))
    by_class: dict[str, list[DatasetSample]] = defaultdict(list)
    for sample in valid_samples:
        by_class[sample.label].append(sample)

    class_day_night: dict[str, tuple[int, int]] = {}
    class_sessions: dict[str, int] = {}
    for label in sorted(by_class):
        cls_samples = by_class[label]
        night_count = sum(1 for s in cls_samples if _is_night(s.timestamp))
        day_count = len(cls_samples) - night_count
        class_day_night[label] = (day_count, night_count)
        class_sessions[label] = len(_group_into_sessions(cls_samples, session_gap_minutes))

    missing_valid_plates = (
        sorted(plate for plate in allowed if plate not in counts) if allowed is not None else []
    )

    return AuditReport(
        total_image_files=total_image_files,
        parsed_samples=len(valid_samples),
        class_counts=counts,
        class_day_night=class_day_night,
        class_sessions=class_sessions,
        unrecognized_files=unrecognized_files,
        invalid_plate_files=invalid_plate_files,
        sandwiched_none_files=sandwiched_none_files,
        missing_valid_plates=missing_valid_plates,
    )


def format_audit_report(report: AuditReport) -> str:
    """Render an `AuditReport` as a concise human-readable text summary."""
    lines = [
        f"Image files scanned: {report.total_image_files} | Valid samples: {report.parsed_samples}",
        "",
        f"{'Class':<10} {'Total':>6} {'Day':>6} {'Night':>6} {'Sessions':>9}",
        "-" * 41,
    ]
    for label, total in report.class_counts.items():
        day_count, night_count = report.class_day_night[label]
        sessions = report.class_sessions[label]
        lines.append(f"{label:<10} {total:>6} {day_count:>6} {night_count:>6} {sessions:>9}")

    if report.missing_valid_plates:
        lines.append(f"\nMissing valid plates (0 images): {', '.join(report.missing_valid_plates)}")
    if report.unrecognized_files:
        lines.append(f"\nUnrecognized filenames ({len(report.unrecognized_files)}):")
        lines.extend(f"  - {name}" for name in report.unrecognized_files[:20])
    if report.invalid_plate_files:
        lines.append(f"\nInvalid plate labels ({len(report.invalid_plate_files)}):")
        lines.extend(f"  - {name} ({plate})" for name, plate in report.invalid_plate_files[:30])
    if report.sandwiched_none_files:
        lines.append(f"\nSandwiched NONE files ({len(report.sandwiched_none_files)}):")
        lines.extend(
            f"  - {name} (between {plate})" for name, plate in report.sandwiched_none_files[:20]
        )
    if (
        not report.missing_valid_plates
        and not report.unrecognized_files
        and not report.invalid_plate_files
        and not report.sandwiched_none_files
    ):
        lines.append("\nNo dataset hygiene issues detected.")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for auditing a TruckTime dataset directory."""
    parser = argparse.ArgumentParser(
        description="Audit a TruckTime dataset folder before training."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder of labeled images")
    parser.add_argument(
        "--plates",
        type=str,
        default=None,
        help="Optional comma-separated list of valid plates (e.g. AF894FG,AF894FH,...)",
    )
    parser.add_argument(
        "--session-gap-minutes",
        type=int,
        default=30,
        help="Gap in minutes separating temporal sessions per class",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any hygiene issue is detected",
    )
    args = parser.parse_args(argv)
    valid_plates = (
        [p.strip().upper() for p in args.plates.split(",") if p.strip()] if args.plates else None
    )
    report = audit_dataset(
        args.data_dir,
        valid_plates=valid_plates,
        session_gap_minutes=args.session_gap_minutes,
    )
    print(format_audit_report(report))
    has_issues = bool(
        report.unrecognized_files
        or report.invalid_plate_files
        or report.sandwiched_none_files
        or report.missing_valid_plates
    )
    if args.strict and has_issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
