"""Unit tests for dataset filename parsing, session-grouped splitting, and threshold calibration."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from src.dataset import (
    NONE_CLASS,
    DatasetSample,
    audit_dataset,
    calibrate_threshold,
    parse_dataset_dir,
    split_by_sessions,
)


def test_parse_dataset_dir_parses_plates_none_and_skips_invalid(tmp_path: Path) -> None:
    (tmp_path / "20261217094115-AF894FG.jpg").write_bytes(b"img")
    (tmp_path / "20261217094215.jpg").write_bytes(b"img")
    (tmp_path / "20261217094315-af894fh.png").write_bytes(b"img")
    (tmp_path / "20261217094415-TOOLONG12.jpg").write_bytes(b"img")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    (tmp_path / "badname.jpg").write_bytes(b"img")

    samples = parse_dataset_dir(tmp_path)

    assert [(s.label, s.path.name) for s in samples] == [
        ("AF894FG", "20261217094115-AF894FG.jpg"),
        (NONE_CLASS, "20261217094215.jpg"),
        ("AF894FH", "20261217094315-af894fh.png"),
    ]
    assert samples[0].timestamp == datetime(2026, 12, 17, 9, 41, 15)


def test_parse_dataset_dir_respects_include_plates(tmp_path: Path) -> None:
    (tmp_path / "20261217094115-AF894FG.jpg").write_bytes(b"img")
    (tmp_path / "20261217094215.jpg").write_bytes(b"img")
    (tmp_path / "20261217094315-AF894FM.jpg").write_bytes(b"img")

    samples = parse_dataset_dir(tmp_path, include_plates=["AF894FG"])

    assert [s.label for s in samples] == ["AF894FG", NONE_CLASS]


def test_split_by_sessions_keeps_temporal_sessions_together() -> None:
    base = datetime(2026, 12, 17, 8, 0, 0)
    samples: list[DatasetSample] = []
    for label in (NONE_CLASS, "AF894FG", "AF894FH"):
        # Session 1: 5 frames, 1 minute apart
        for i in range(5):
            ts = base + timedelta(minutes=i)
            samples.append(
                DatasetSample(path=Path(f"{label}_s1_{i}.jpg"), label=label, timestamp=ts)
            )
        # Session 2: 2 hours later, 5 frames, 1 minute apart
        for i in range(5):
            ts = base + timedelta(hours=2, minutes=i)
            samples.append(
                DatasetSample(path=Path(f"{label}_s2_{i}.jpg"), label=label, timestamp=ts)
            )

    train, val = split_by_sessions(samples, val_ratio=0.5, session_gap_minutes=30, seed=42)

    assert len(train) + len(val) == len(samples)
    train_sessions = {(s.label, s.path.name.split("_")[1]) for s in train}
    val_sessions = {(s.label, s.path.name.split("_")[1]) for s in val}
    assert train_sessions.isdisjoint(val_sessions)
    assert {s.label for s in train} == {NONE_CLASS, "AF894FG", "AF894FH"}
    assert {s.label for s in val} == {NONE_CLASS, "AF894FG", "AF894FH"}


def test_split_by_sessions_falls_back_chronologically_for_single_session() -> None:
    base = datetime(2026, 12, 17, 8, 0, 0)
    samples = [
        DatasetSample(
            path=Path(f"frame_{i}.jpg"),
            label="AF894FG",
            timestamp=base + timedelta(minutes=i),
        )
        for i in range(10)
    ]

    train, val = split_by_sessions(samples, val_ratio=0.2, session_gap_minutes=30, seed=42)

    assert len(train) == 8
    assert len(val) == 2
    assert max(s.timestamp for s in train) < min(s.timestamp for s in val)


def test_split_by_sessions_avoids_starving_train_on_unbalanced_sessions() -> None:
    base = datetime(2026, 12, 17, 8, 0, 0)
    # One huge session (180 frames) and one small session (5 frames)
    huge = [
        DatasetSample(
            path=Path(f"huge_{i}.jpg"), label="AF894FG", timestamp=base + timedelta(minutes=i)
        )
        for i in range(180)
    ]
    small = [
        DatasetSample(
            path=Path(f"small_{i}.jpg"),
            label="AF894FG",
            timestamp=base + timedelta(hours=6, minutes=i),
        )
        for i in range(5)
    ]
    samples = huge + small

    for seed in range(10):
        train, val = split_by_sessions(samples, val_ratio=0.2, session_gap_minutes=30, seed=seed)
        assert len(train) == 180
        assert len(val) == 5


def test_calibrate_threshold_selects_high_f1_threshold() -> None:
    # Classes: 0=NONE, 1=AF894FG, 2=AF894FH
    # Uncertain wrong plate predictions have prob 0.55; true plate predictions have prob 0.90.
    probs = np.array(
        [
            [0.45, 0.55, 0.00],  # true NONE, wrong uncertain AF894FG
            [0.45, 0.00, 0.55],  # true NONE, wrong uncertain AF894FH
            [0.95, 0.03, 0.02],  # true NONE, confident NONE
            [0.05, 0.90, 0.05],  # true AF894FG
            [0.05, 0.90, 0.05],  # true AF894FG
            [0.05, 0.05, 0.90],  # true AF894FH
            [0.05, 0.05, 0.90],  # true AF894FH
        ],
        dtype=np.float32,
    )
    y_true = np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int64)

    threshold = calibrate_threshold(probs, y_true, none_index=0, fallback=0.75)

    assert 0.60 <= threshold <= 0.89


def test_audit_dataset_detects_invalid_plates_sandwiched_none_and_day_night(tmp_path: Path) -> None:
    (tmp_path / "20261217100000-AF894FG.jpg").write_bytes(b"img")  # day
    (tmp_path / "20261217100100.jpg").write_bytes(b"img")  # sandwiched NONE between AF894FG
    (tmp_path / "20261217100200-AF894FG.jpg").write_bytes(b"img")  # day
    (tmp_path / "20261217230000-AF894FG.jpg").write_bytes(b"img")  # night
    (tmp_path / "20261217230500-FF894FG.jpg").write_bytes(b"img")  # invalid plate
    (tmp_path / "weird_file.jpg").write_bytes(b"img")  # unrecognized name

    report = audit_dataset(tmp_path, valid_plates={"AF894FG", "AF894FH"})

    assert report.total_image_files == 6
    assert report.unrecognized_files == ["weird_file.jpg"]
    assert report.invalid_plate_files == [("20261217230500-FF894FG.jpg", "FF894FG")]
    assert report.sandwiched_none_files == [("20261217100100.jpg", "AF894FG")]
    assert report.class_day_night["AF894FG"] == (2, 1)
    assert report.missing_valid_plates == ["AF894FH"]
