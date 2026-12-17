"""Shared model metadata schema and image preprocessing for training and ONNX inference."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def validate_roi(roi: tuple[float, float, float, float] | None) -> None:
    """Validate optional normalized ROI coordinates (x1, y1, x2, y2) in [0.0, 1.0]."""
    if roi is None:
        return
    if len(roi) != 4:
        raise ValueError(f"Expected ROI with 4 floats (x1, y1, x2, y2), got {roi!r}")
    x1, y1, x2, y2 = roi
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(
            f"Invalid normalized ROI {roi!r}; expected 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1"
        )


@dataclass(frozen=True)
class ModelMetadata:
    """Portable metadata accompanying `plate_classifier.onnx`."""

    schema_version: int
    architecture: str
    classes: tuple[str, ...]
    none_class: str
    input_width: int
    input_height: int
    roi: tuple[float, float, float, float] | None = None
    mean: tuple[float, float, float] = DEFAULT_MEAN
    std: tuple[float, float, float] = DEFAULT_STD
    recommended_threshold: float = 0.75
    trained_at: str = ""
    metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError("input_width and input_height must be > 0")
        if not self.classes:
            raise ValueError("classes must not be empty")
        if self.none_class not in self.classes:
            raise ValueError(f"none_class {self.none_class!r} must be present in classes")
        if not (0.0 <= self.recommended_threshold <= 1.0):
            raise ValueError("recommended_threshold must be within [0.0, 1.0]")
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("mean and std must each have 3 values")
        if any(value <= 0.0 for value in self.std):
            raise ValueError("All std values must be > 0.0")
        validate_roi(self.roi)


def save_metadata(metadata: ModelMetadata, path: str | Path) -> None:
    """Serialize `ModelMetadata` to JSON on disk, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": metadata.schema_version,
        "architecture": metadata.architecture,
        "classes": list(metadata.classes),
        "none_class": metadata.none_class,
        "input_width": metadata.input_width,
        "input_height": metadata.input_height,
        "roi": list(metadata.roi) if metadata.roi is not None else None,
        "mean": list(metadata.mean),
        "std": list(metadata.std),
        "recommended_threshold": metadata.recommended_threshold,
        "trained_at": metadata.trained_at,
        "metrics": dict(metadata.metrics),
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_metadata(path: str | Path) -> ModelMetadata:
    """Load and validate `ModelMetadata` from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_roi = raw.get("roi")
    roi: tuple[float, float, float, float] | None = None
    if raw_roi is not None:
        if not isinstance(raw_roi, list) or len(raw_roi) != 4:
            raise ValueError(f"Invalid ROI in metadata: {raw_roi!r}")
        roi = (float(raw_roi[0]), float(raw_roi[1]), float(raw_roi[2]), float(raw_roi[3]))

    raw_mean = raw.get("mean", list(DEFAULT_MEAN))
    raw_std = raw.get("std", list(DEFAULT_STD))
    if len(raw_mean) != 3 or len(raw_std) != 3:
        raise ValueError("mean and std must each contain 3 numeric values")

    return ModelMetadata(
        schema_version=int(raw.get("schema_version", 1)),
        architecture=str(raw["architecture"]),
        classes=tuple(str(c) for c in raw["classes"]),
        none_class=str(raw["none_class"]),
        input_width=int(raw["input_width"]),
        input_height=int(raw["input_height"]),
        roi=roi,
        mean=(float(raw_mean[0]), float(raw_mean[1]), float(raw_mean[2])),
        std=(float(raw_std[0]), float(raw_std[1]), float(raw_std[2])),
        recommended_threshold=float(raw.get("recommended_threshold", 0.75)),
        trained_at=str(raw.get("trained_at", "")),
        metrics={str(k): float(v) for k, v in dict(raw.get("metrics", {})).items()},
    )


def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
    """Normalize 2D grayscale, 1-channel, or 4-channel BGRA frames into 3-channel BGR."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 1:
        return cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def apply_roi(frame: np.ndarray, roi: tuple[float, float, float, float] | None) -> np.ndarray:
    """Crop a frame using normalized ROI coordinates `(x1, y1, x2, y2)` in `[0.0, 1.0]`."""
    if roi is None:
        return frame
    validate_roi(roi)
    height, width = frame.shape[:2]
    x1 = max(0, min(width - 1, int(round(roi[0] * width))))
    y1 = max(0, min(height - 1, int(round(roi[1] * height))))
    x2 = max(x1 + 1, min(width, int(round(roi[2] * width))))
    y2 = max(y1 + 1, min(height, int(round(roi[3] * height))))
    return frame[y1:y2, x1:x2]


def preprocess_frame(frame: np.ndarray, metadata: ModelMetadata) -> np.ndarray:
    """Convert an OpenCV frame into a normalized `(1, 3, H, W)` float32 NCHW tensor."""
    bgr = _ensure_bgr(frame)
    cropped = apply_roi(bgr, metadata.roi)
    resized = cv2.resize(
        cropped,
        (metadata.input_width, metadata.input_height),
        interpolation=cv2.INTER_AREA,
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array(metadata.mean, dtype=np.float32)
    std = np.array(metadata.std, dtype=np.float32)
    normalized = (rgb - mean) / std
    chw = np.transpose(normalized, (2, 0, 1))
    return np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)
