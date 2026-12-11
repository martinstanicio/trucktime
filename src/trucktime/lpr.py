"""CPU-only ONNX license plate recognizer with CLAHE preprocessing and burst consensus."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import math
import numbers
import statistics
from typing import Any

import cv2
from fast_alpr import ALPR
import numpy as np
import structlog

from trucktime.plate_validator import PlateValidationResult, resolve_plate

logger = structlog.get_logger(__name__)

_NO_PLATE_RESULT = PlateValidationResult(
    plate=None, is_high_confidence=False, used_fuzzy_match=False
)


@dataclass(frozen=True)
class PlateDetection:
    """Single full-frame license plate detection with scalar OCR confidence."""

    text: str
    confidence: float
    area: float


def _extract_scalar_confidence(raw_confidence: Any) -> float | None:
    """Collapse scalar or per-character OCR confidences into a single float."""
    if raw_confidence is None or isinstance(raw_confidence, bool):
        return None
    if isinstance(raw_confidence, numbers.Real):
        val = float(raw_confidence)
        return val if math.isfinite(val) else 0.0
    if isinstance(raw_confidence, Sequence) and not isinstance(raw_confidence, (str, bytes)):
        if not raw_confidence:
            return None
        val = float(statistics.mean(float(value) for value in raw_confidence))
        return val if math.isfinite(val) else 0.0
    return None


def _to_plate_detection(result: Any) -> PlateDetection | None:
    """Convert an ALPRResult-like object to a PlateDetection, or None if unusable."""
    ocr = getattr(result, "ocr", None)
    detection = getattr(result, "detection", None)
    if ocr is None or detection is None:
        return None

    text = getattr(ocr, "text", None)
    if not text:
        return None

    confidence = _extract_scalar_confidence(getattr(ocr, "confidence", None))
    if confidence is None:
        return None

    bbox = getattr(detection, "bounding_box", None)
    if bbox is None:
        return None

    width = max(0.0, float(bbox.x2) - float(bbox.x1))
    height = max(0.0, float(bbox.y2) - float(bbox.y1))
    return PlateDetection(text=str(text), confidence=confidence, area=width * height)


class PlateRecognizer:
    """Full-frame CPU ONNX license plate recognizer with burst voting."""

    def __init__(
        self,
        high_conf: float = 0.85,
        medium_conf: float = 0.55,
        max_fuzzy_distance: int = 1,
        alpr_backend: Any | None = None,
    ) -> None:
        if not (0.0 <= medium_conf < high_conf <= 1.0):
            raise ValueError("Expected 0.0 <= medium_conf < high_conf <= 1.0")
        if max_fuzzy_distance < 0:
            raise ValueError("max_fuzzy_distance must be >= 0")

        self.high_conf = high_conf
        self.medium_conf = medium_conf
        self.max_fuzzy_distance = max_fuzzy_distance
        self._alpr_backend = alpr_backend
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def recognize_burst(
        self, frames: Sequence[np.ndarray], known_plates: Sequence[str]
    ) -> PlateValidationResult:
        """Analyze a burst of full camera frames and return the consensus plate."""
        if not frames:
            return _NO_PLATE_RESULT

        backend = self._get_backend()
        frame_results: list[PlateValidationResult] = []
        for frame in frames:
            if frame is None or frame.size == 0:
                continue
            enhanced = self._enhance_contrast(frame)
            try:
                raw_predictions = backend.predict(enhanced)
            except Exception as exc:
                logger.warning("lpr_frame_predict_failed", error=str(exc))
                continue
            detection = self._select_primary_detection(raw_predictions)
            if detection is None:
                continue

            validated = resolve_plate(
                raw_text=detection.text,
                confidence=detection.confidence,
                known_plates=known_plates,
                high_conf=self.high_conf,
                medium_conf=self.medium_conf,
                max_distance=self.max_fuzzy_distance,
            )
            if validated.plate is not None:
                frame_results.append(validated)

        if not frame_results:
            return _NO_PLATE_RESULT

        return self._aggregate_consensus(frame_results)

    def _get_backend(self) -> Any:
        if self._alpr_backend is None:
            logger.info("initializing_cpu_alpr_backend")
            self._alpr_backend = ALPR(
                detector_providers=["CPUExecutionProvider"],
                ocr_device="cpu",
                ocr_providers=["CPUExecutionProvider"],
            )
        return self._alpr_backend

    def _enhance_contrast(self, frame: np.ndarray) -> np.ndarray:
        """Apply CLAHE on the luminance channel for BGR frames or safely adapt grayscale."""
        if frame.ndim == 2:
            enhanced_gray = self._clahe.apply(frame)
            return cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)

        if frame.ndim == 3 and frame.shape[2] == 1:
            enhanced_gray = self._clahe.apply(frame[:, :, 0])
            return cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)

        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        if frame.ndim == 3 and frame.shape[2] == 3:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            enhanced_l = self._clahe.apply(l_channel)
            merged = cv2.merge((enhanced_l, a_channel, b_channel))
            return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

        return frame

    def _select_primary_detection(self, raw_predictions: Sequence[Any]) -> PlateDetection | None:
        detections = [
            det for item in raw_predictions if (det := _to_plate_detection(item)) is not None
        ]
        if not detections:
            return None
        return max(detections, key=lambda det: (det.area, det.confidence))

    def _aggregate_consensus(
        self, frame_results: Sequence[PlateValidationResult]
    ) -> PlateValidationResult:
        grouped: dict[str, list[PlateValidationResult]] = defaultdict(list)
        for result in frame_results:
            if result.plate is not None:
                grouped[result.plate].append(result)

        best_plate, best_group = max(
            grouped.items(),
            key=lambda item: (
                len(item[1]),
                sum(1 for res in item[1] if res.is_high_confidence),
                sum(1 for res in item[1] if not res.used_fuzzy_match),
            ),
        )
        return PlateValidationResult(
            plate=best_plate,
            is_high_confidence=any(res.is_high_confidence for res in best_group),
            used_fuzzy_match=all(res.used_fuzzy_match for res in best_group),
        )
