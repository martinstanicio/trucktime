"""Unit tests for shared model metadata schema and frame preprocessing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.model_io import ModelMetadata, load_metadata, preprocess_frame, save_metadata


def _make_metadata(**overrides: object) -> ModelMetadata:
    defaults: dict[str, object] = {
        "schema_version": 1,
        "architecture": "mobilenet_v3_large",
        "classes": ("NONE", "AF894FG", "AF894FH"),
        "none_class": "NONE",
        "input_width": 64,
        "input_height": 36,
        "roi": None,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "recommended_threshold": 0.75,
        "trained_at": "2026-12-17T12:00:00",
        "metrics": {"val_accuracy": 0.98, "val_macro_f1": 0.97},
    }
    defaults.update(overrides)
    return ModelMetadata(**defaults)  # type: ignore[arg-type]


@pytest.mark.parametrize("roi", [None, (0.1, 0.2, 0.9, 0.8)])
def test_save_and_load_metadata_roundtrip(tmp_path: Path, roi) -> None:
    meta = _make_metadata(roi=roi)
    meta_path = tmp_path / "models" / "plate_classifier.json"

    save_metadata(meta, meta_path)
    loaded = load_metadata(meta_path)

    assert loaded == meta


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"roi": [-0.1, 0.0, 0.5, 0.5]},
        {"roi": [0.5, 0.0, 0.5, 1.0]},
        {"roi": [0.0, 0.8, 1.0, 0.2]},
        {"roi": [0.0, 0.0, 1.2, 1.0]},
        {"none_class": "MISSING"},
    ],
)
def test_load_metadata_rejects_invalid_roi_and_missing_none_class(
    tmp_path: Path, bad_payload: dict[str, object]
) -> None:
    meta_path = tmp_path / "bad.json"
    base = {
        "schema_version": 1,
        "architecture": "mobilenet_v3_large",
        "classes": ["NONE", "AF894FG"],
        "none_class": "NONE",
        "input_width": 64,
        "input_height": 36,
        "roi": None,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "recommended_threshold": 0.75,
        "trained_at": "2026-12-17T12:00:00",
        "metrics": {},
    }
    base.update(bad_payload)
    meta_path.write_text(json.dumps(base), encoding="utf-8")

    with pytest.raises(ValueError):
        load_metadata(meta_path)


def test_preprocess_frame_shape_dtype_and_channel_order() -> None:
    meta = _make_metadata(
        input_width=64,
        input_height=36,
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
    )
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[:, :] = (10, 20, 30)  # BGR: B=10, G=20, R=30

    tensor = preprocess_frame(frame, meta)

    assert tensor.shape == (1, 3, 36, 64)
    assert tensor.dtype == np.float32
    assert np.allclose(tensor[0, 0], 30.0 / 255.0, atol=1e-5)  # R
    assert np.allclose(tensor[0, 1], 20.0 / 255.0, atol=1e-5)  # G
    assert np.allclose(tensor[0, 2], 10.0 / 255.0, atol=1e-5)  # B


def test_preprocess_frame_applies_normalized_roi_before_resize() -> None:
    meta = _make_metadata(
        input_width=32,
        input_height=18,
        roi=(0.5, 0.0, 1.0, 0.5),
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
    )
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[0:50, 0:100] = (0, 0, 50)
    frame[0:50, 100:200] = (0, 255, 0)  # Top-right quadrant: pure green
    frame[50:100, 0:100] = (50, 0, 0)
    frame[50:100, 100:200] = (50, 50, 50)

    tensor = preprocess_frame(frame, meta)

    assert tensor.shape == (1, 3, 18, 32)
    assert np.allclose(tensor[0, 0], 0.0, atol=1e-5)
    assert np.allclose(tensor[0, 1], 1.0, atol=1e-5)
    assert np.allclose(tensor[0, 2], 0.0, atol=1e-5)


def test_preprocess_frame_handles_grayscale_and_bgra() -> None:
    meta = _make_metadata(input_width=32, input_height=18)
    gray = np.full((64, 64), 128, dtype=np.uint8)
    bgra = np.full((64, 64, 4), 128, dtype=np.uint8)

    gray_out = preprocess_frame(gray, meta)
    bgra_out = preprocess_frame(bgra, meta)

    assert gray_out.shape == (1, 3, 18, 32)
    assert gray_out.dtype == np.float32
    assert bgra_out.shape == (1, 3, 18, 32)
    assert bgra_out.dtype == np.float32
