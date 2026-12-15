"""CPU-only ONNX license plate recognizer with CLAHE preprocessing and burst consensus."""

from __future__ import annotations

import math
import numbers
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import cv2
import numpy as np
import structlog
from fast_alpr import ALPR

from src.plate_validator import PlateValidationResult, resolve_plate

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


def _build_gamma_lut(gamma: float) -> np.ndarray:
    """Build an 8-bit lookup table for fast non-linear gamma correction."""
    table = [min(255, max(0, round(((i / 255.0) ** gamma) * 255))) for i in range(256)]
    return np.array(table, dtype=np.uint8)


def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
    """Normalize 2D/1-channel grayscale or BGRA frames to 3-channel BGR."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 1:
        return cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def _apply_clahe(frame: np.ndarray, clahe: cv2.CLAHE) -> np.ndarray:
    """Apply CLAHE on luminance channel for BGR frames or directly on grayscale."""
    if frame.ndim == 2:
        return cv2.cvtColor(clahe.apply(frame), cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 1:
        return cv2.cvtColor(clahe.apply(frame[:, :, 0]), cv2.COLOR_GRAY2BGR)
    bgr = _ensure_bgr(frame)
    if bgr.ndim == 3 and bgr.shape[2] == 3:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        merged = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return bgr


class PlateRecognizer:
    """Full-frame CPU ONNX license plate recognizer with burst voting."""

    def __init__(
        self,
        high_conf: float = 0.85,
        medium_conf: float = 0.55,
        max_fuzzy_distance: int = 1,
        alpr_backend: Any | None = None,
        detector_model: str = "yolo-v9-s-608-license-plate-end2end",
    ) -> None:
        if not (0.0 <= medium_conf < high_conf <= 1.0):
            raise ValueError("Expected 0.0 <= medium_conf < high_conf <= 1.0")
        if max_fuzzy_distance < 0:
            raise ValueError("max_fuzzy_distance must be >= 0")

        self.high_conf = high_conf
        self.medium_conf = medium_conf
        self.max_fuzzy_distance = max_fuzzy_distance
        self.detector_model = detector_model
        self._alpr_backend = alpr_backend
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._strong_clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        self._gamma_bright_lut = _build_gamma_lut(0.55)
        self._gamma_dark_lut = _build_gamma_lut(1.7)
        self._fallback_variants: tuple[tuple[str, Callable[[np.ndarray], np.ndarray]], ...] = (
            ("gamma_bright", lambda f: cv2.LUT(_ensure_bgr(f), self._gamma_bright_lut)),
            ("gamma_dark", lambda f: cv2.LUT(_ensure_bgr(f), self._gamma_dark_lut)),
            ("contrast_bright", lambda f: cv2.convertScaleAbs(_ensure_bgr(f), alpha=1.4, beta=20)),
            ("contrast_dark", lambda f: cv2.convertScaleAbs(_ensure_bgr(f), alpha=1.3, beta=-30)),
            ("clahe_strong", lambda f: _apply_clahe(f, self._strong_clahe)),
        )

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
            validated = self._recognize_frame_with_fallback(backend, frame, known_plates)
            if validated is not None:
                frame_results.append(validated)

        if not frame_results:
            return _NO_PLATE_RESULT

        return self._aggregate_consensus(frame_results)

    def _recognize_frame_with_fallback(
        self,
        backend: Any,
        frame: np.ndarray,
        known_plates: Sequence[str],
    ) -> PlateValidationResult | None:
        primary = self._predict_and_validate(backend, self._enhance_contrast(frame), known_plates)
        if primary is not None:
            return primary

        for variant_name, transform in self._fallback_variants:
            candidate = self._predict_and_validate(backend, transform(frame), known_plates)
            if candidate is not None:
                logger.debug(
                    "lpr_lighting_fallback_succeeded",
                    variant=variant_name,
                    plate=candidate.plate,
                )
                return candidate
        return None

    def _predict_and_validate(
        self,
        backend: Any,
        processed_frame: np.ndarray,
        known_plates: Sequence[str],
    ) -> PlateValidationResult | None:
        try:
            raw_predictions = backend.predict(processed_frame)
        except Exception as exc:
            logger.warning("lpr_frame_predict_failed", error=str(exc))
            return None
        detection = self._select_primary_detection(raw_predictions)
        if detection is None:
            return None

        validated = resolve_plate(
            raw_text=detection.text,
            confidence=detection.confidence,
            known_plates=known_plates,
            high_conf=self.high_conf,
            medium_conf=self.medium_conf,
            max_distance=self.max_fuzzy_distance,
        )
        return validated if validated.plate is not None else None

    def _get_backend(self) -> Any:
        if self._alpr_backend is None:
            logger.info("initializing_cpu_alpr_backend", detector_model=self.detector_model)
            self._alpr_backend = ALPR(
                detector_model=cast(Any, self.detector_model),
                detector_providers=["CPUExecutionProvider"],
                ocr_device="cpu",
                ocr_providers=["CPUExecutionProvider"],
            )
        return self._alpr_backend

    def _enhance_contrast(self, frame: np.ndarray) -> np.ndarray:
        """Apply primary CLAHE on luminance channel for BGR frames or adapt grayscale."""
        return _apply_clahe(frame, self._clahe)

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
