from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from fast_alpr.alpr import ALPRResult
from fast_alpr.base import OcrResult
from open_image_models.detection.core.base import BoundingBox, DetectionResult

from src.lpr import PlateDetection, PlateRecognizer, _extract_scalar_confidence
from src.plate_validator import PlateValidationResult


class FakeAlprBackend:
    """Fake ALPR backend returning scripted per-frame detections."""

    def __init__(self, responses: Sequence[list[ALPRResult]]) -> None:
        self._responses = list(responses)
        self.received_frames: list[np.ndarray] = []

    def predict(self, frame: np.ndarray) -> list[ALPRResult]:
        idx = len(self.received_frames)
        self.received_frames.append(frame)
        if idx < len(self._responses):
            return self._responses[idx]
        return []


def _make_alpr_result(
    text: str,
    confidence: float | list[float],
    bbox: tuple[int, int, int, int],
    det_conf: float = 0.95,
) -> ALPRResult:
    x1, y1, x2, y2 = bbox
    return ALPRResult(
        detection=DetectionResult(
            label="License Plate",
            confidence=det_conf,
            bounding_box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        ),
        ocr=OcrResult(text=text, confidence=confidence),
    )


def _make_bgr_frame(height: int = 120, width: int = 160) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def test_selects_largest_area_when_multiple_plates_in_frame():
    small_plate = _make_alpr_result("XY999ZZ", 0.98, bbox=(10, 10, 60, 30))  # area = 1000
    large_plate = _make_alpr_result("AA123BB", 0.90, bbox=(100, 100, 300, 180))  # area = 16000
    backend = FakeAlprBackend([[small_plate, large_plate]])
    recognizer = PlateRecognizer(alpr_backend=backend)

    result = recognizer.recognize_burst([_make_bgr_frame()], known_plates=[])

    assert result == PlateValidationResult(
        plate="AA123BB", is_high_confidence=True, used_fuzzy_match=False
    )


def test_burst_consensus_picks_majority_high_confidence():
    backend = FakeAlprBackend(
        [
            [_make_alpr_result("AA123BB", 0.90, bbox=(50, 50, 250, 130))],
            [_make_alpr_result("AA128BB", 0.60, bbox=(50, 50, 250, 130))],
            [_make_alpr_result("AA123BB", 0.90, bbox=(50, 50, 250, 130))],
        ]
    )
    recognizer = PlateRecognizer(alpr_backend=backend)

    result = recognizer.recognize_burst(
        [_make_bgr_frame(), _make_bgr_frame(), _make_bgr_frame()],
        known_plates=[],
    )

    assert result == PlateValidationResult(
        plate="AA123BB", is_high_confidence=True, used_fuzzy_match=False
    )


def test_empty_burst_or_no_detections_returns_none():
    empty_backend = FakeAlprBackend([])
    recognizer_empty = PlateRecognizer(alpr_backend=empty_backend)
    assert recognizer_empty.recognize_burst([], known_plates=[]) == PlateValidationResult(
        plate=None, is_high_confidence=False, used_fuzzy_match=False
    )

    no_det_backend = FakeAlprBackend([[], []])
    recognizer_no_det = PlateRecognizer(alpr_backend=no_det_backend)
    assert recognizer_no_det.recognize_burst(
        [_make_bgr_frame(), _make_bgr_frame()],
        known_plates=["AA123BB"],
    ) == PlateValidationResult(plate=None, is_high_confidence=False, used_fuzzy_match=False)


def test_burst_strips_101_and_uses_fuzzy_match_when_medium_conf():
    backend = FakeAlprBackend(
        [
            [_make_alpr_result("101 AA128BB", 0.70, bbox=(20, 20, 220, 100))],
        ]
    )
    recognizer = PlateRecognizer(alpr_backend=backend)

    result = recognizer.recognize_burst(
        [_make_bgr_frame()],
        known_plates=["AA123BB"],
    )

    assert result == PlateValidationResult(
        plate="AA123BB", is_high_confidence=False, used_fuzzy_match=True
    )


def test_tie_breaks_equal_area_by_confidence_and_supports_char_confidence_list():
    first = _make_alpr_result("XY999ZZ", [0.60, 0.65, 0.65], bbox=(0, 0, 100, 50))
    second = _make_alpr_result("AA123BB", [0.90, 0.92, 0.91], bbox=(10, 10, 110, 60))
    backend = FakeAlprBackend([[first, second]])
    recognizer = PlateRecognizer(alpr_backend=backend)

    result = recognizer.recognize_burst([_make_bgr_frame()], known_plates=[])

    assert result == PlateValidationResult(
        plate="AA123BB", is_high_confidence=True, used_fuzzy_match=False
    )


def test_grayscale_frame_is_handled_and_clahe_runs():
    gray_frame = np.full((100, 150), 128, dtype=np.uint8)
    gray_frame[10:40, 10:40] = 60
    backend = FakeAlprBackend([[_make_alpr_result("ABC456", 0.90, bbox=(10, 10, 100, 50))]])
    recognizer = PlateRecognizer(alpr_backend=backend)

    result = recognizer.recognize_burst([gray_frame], known_plates=[])

    assert result == PlateValidationResult(
        plate="ABC456", is_high_confidence=True, used_fuzzy_match=False
    )
    assert len(backend.received_frames) == 1
    assert backend.received_frames[0].shape == (100, 150, 3)


def test_consensus_merges_high_confidence_and_fuzzy_reads_for_same_plate():
    backend = FakeAlprBackend(
        [
            [_make_alpr_result("AA128BB", 0.70, bbox=(20, 20, 220, 100))],
            [_make_alpr_result("AA123BB", 0.90, bbox=(20, 20, 220, 100))],
        ]
    )
    recognizer = PlateRecognizer(alpr_backend=backend)

    result = recognizer.recognize_burst(
        [_make_bgr_frame(), _make_bgr_frame()],
        known_plates=["AA123BB"],
    )

    assert result == PlateValidationResult(
        plate="AA123BB", is_high_confidence=True, used_fuzzy_match=False
    )


def test_lazy_loads_cpu_only_alpr_on_first_predict(monkeypatch):
    created_kwargs: list[dict] = []

    class StubALPR:
        def __init__(self, **kwargs):
            created_kwargs.append(kwargs)

        def predict(self, frame: np.ndarray) -> list[ALPRResult]:
            return [_make_alpr_result("AA123BB", 0.91, bbox=(0, 0, 100, 50))]

    monkeypatch.setattr("src.lpr.ALPR", StubALPR)

    recognizer = PlateRecognizer()
    assert created_kwargs == []

    result = recognizer.recognize_burst([_make_bgr_frame()], known_plates=[])

    assert len(created_kwargs) == 1
    assert created_kwargs[0]["detector_model"] == "yolo-v9-s-608-license-plate-end2end"
    assert created_kwargs[0]["detector_providers"] == ["CPUExecutionProvider"]
    assert created_kwargs[0]["ocr_providers"] == ["CPUExecutionProvider"]
    assert result.plate == "AA123BB"
    assert PlateDetection(text="AA123BB", confidence=0.91, area=5000.0).text == "AA123BB"


def test_extract_scalar_confidence_handles_numpy_float32_and_non_finite():
    assert _extract_scalar_confidence(np.float32(0.875)) == pytest.approx(0.875)
    assert _extract_scalar_confidence([np.float32(0.8), np.float32(0.9)]) == pytest.approx(0.85)
    assert _extract_scalar_confidence(float("nan")) == 0.0
    assert _extract_scalar_confidence(np.float32("nan")) == 0.0
    assert _extract_scalar_confidence(float("inf")) == 0.0
    assert _extract_scalar_confidence([0.9, float("nan")]) == 0.0
    assert _extract_scalar_confidence(True) is None


def test_recognize_burst_continues_when_single_frame_predict_raises():
    class FlakyBackend:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, frame: np.ndarray) -> list[ALPRResult]:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("onnx runtime glitch")
            return [_make_alpr_result("AA123BB", 0.92, bbox=(20, 20, 220, 100))]

    recognizer = PlateRecognizer(alpr_backend=FlakyBackend())
    result = recognizer.recognize_burst(
        [_make_bgr_frame(), _make_bgr_frame()],
        known_plates=[],
    )

    assert result == PlateValidationResult(
        plate="AA123BB", is_high_confidence=True, used_fuzzy_match=False
    )


def test_lighting_fallback_rescues_missed_primary_read_and_stops_early():
    # Primary CLAHE misses ([]) -> gamma_bright misses ([]) -> gamma_dark succeeds!
    backend = FakeAlprBackend(
        [
            [],
            [],
            [_make_alpr_result("AA123BB", 0.91, bbox=(20, 20, 220, 100))],
        ]
    )
    recognizer = PlateRecognizer(alpr_backend=backend)
    result = recognizer.recognize_burst([_make_bgr_frame()], known_plates=[])

    assert result == PlateValidationResult(
        plate="AA123BB", is_high_confidence=True, used_fuzzy_match=False
    )
    # Stopped after the 3rd attempt (gamma_dark) instead of running all 6 variants
    assert len(backend.received_frames) == 3
