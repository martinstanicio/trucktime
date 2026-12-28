"""Unit tests for the custom ONNX PlateRecognizer."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np

from src.lpr import PlateRecognizer, RecognitionResult
from src.model_io import ModelMetadata


class FakeOnnxSession:
    """Minimal stand-in for onnxruntime.InferenceSession."""

    def __init__(self, outputs: Sequence[np.ndarray | Exception]) -> None:
        self._outputs = list(outputs)
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[Any]:
        return [SimpleNamespace(name="input")]

    def run(self, _output_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append(feed)
        idx = min(len(self.calls) - 1, len(self._outputs) - 1)
        item = self._outputs[idx]
        if isinstance(item, Exception):
            raise item
        return [item]


def _make_metadata(
    classes: tuple[str, ...] = ("NONE", "AF894FG", "AF894FH", "AF894FM"),
    recommended_threshold: float = 0.75,
) -> ModelMetadata:
    return ModelMetadata(
        schema_version=1,
        architecture="mobilenet_v3_large",
        classes=classes,
        none_class="NONE",
        input_width=32,
        input_height=18,
        recommended_threshold=recommended_threshold,
    )


def _frame(value: int = 100) -> np.ndarray:
    return np.full((36, 64, 3), value, dtype=np.uint8)


def test_recognize_burst_returns_predicted_plate() -> None:
    meta = _make_metadata()
    session = FakeOnnxSession([np.array([[0.0, 10.0, 0.0, 0.0]], dtype=np.float32)])
    recognizer = PlateRecognizer(session=session, metadata=meta)

    result = recognizer.recognize_burst([_frame()])

    assert result.plate == "AF894FG"
    assert result.confidence > 0.99
    assert len(session.calls) == 1
    assert session.calls[0]["input"].shape == (1, 3, 18, 32)


def test_recognize_burst_averages_softmax_across_burst() -> None:
    meta = _make_metadata()
    # Frame 1 slightly favors AF894FH; frames 2 & 3 strongly favor AF894FG.
    session = FakeOnnxSession(
        [
            np.array([[0.0, 1.0, 1.2, 0.0]], dtype=np.float32),
            np.array([[0.0, 8.0, 0.0, 0.0]], dtype=np.float32),
            np.array([[0.0, 8.0, 0.0, 0.0]], dtype=np.float32),
        ]
    )
    recognizer = PlateRecognizer(session=session, metadata=meta)

    result = recognizer.recognize_burst([_frame(1), _frame(2), _frame(3)])

    assert result.plate == "AF894FG"
    assert result.confidence > 0.75


def test_recognize_burst_returns_none_for_none_class() -> None:
    meta = _make_metadata()
    session = FakeOnnxSession([np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float32)])
    recognizer = PlateRecognizer(session=session, metadata=meta)

    result = recognizer.recognize_burst([_frame()])

    assert result.plate is None
    assert result.confidence > 0.99


def test_recognize_burst_returns_none_below_threshold() -> None:
    # Softmax of [0.0, 1.5, 0.5, 0.0] gives ~0.618 for AF894FG
    logits = np.array([[0.0, 1.5, 0.5, 0.0]], dtype=np.float32)
    meta = _make_metadata(recommended_threshold=0.75)

    # Uses metadata.recommended_threshold (0.75) -> rejected
    rec_default = PlateRecognizer(session=FakeOnnxSession([logits]), metadata=meta)
    res_default = rec_default.recognize_burst([_frame()])
    assert res_default.plate is None
    assert 0.5 < res_default.confidence < 0.75

    # Explicit override (0.50) -> accepted
    rec_override = PlateRecognizer(
        session=FakeOnnxSession([logits]),
        metadata=meta,
        confidence_threshold=0.50,
    )
    res_override = rec_override.recognize_burst([_frame()])
    assert res_override.plate == "AF894FG"


def test_recognize_burst_handles_empty_burst_and_failing_frames() -> None:
    meta = _make_metadata()
    rec_empty = PlateRecognizer(session=FakeOnnxSession([]), metadata=meta)
    assert rec_empty.recognize_burst([]) == RecognitionResult(plate=None, confidence=0.0)

    rec_fail = PlateRecognizer(
        session=FakeOnnxSession([RuntimeError("onnx crash")]),
        metadata=meta,
    )
    assert rec_fail.recognize_burst([_frame()]) == RecognitionResult(plate=None, confidence=0.0)


def test_recognize_burst_skips_non_finite_logits() -> None:
    meta = _make_metadata()
    session = FakeOnnxSession(
        [
            np.array([[np.nan, 1.0, 0.0, 0.0]], dtype=np.float32),
            np.array([[0.0, np.inf, 0.0, 0.0]], dtype=np.float32),
            np.array([[0.0, 10.0, 0.0, 0.0]], dtype=np.float32),
        ]
    )
    recognizer = PlateRecognizer(session=session, metadata=meta)

    result = recognizer.recognize_burst([_frame(1), _frame(2), _frame(3)])

    assert result.plate == "AF894FG"
    assert result.confidence > 0.99


def test_get_model_plates_excludes_none_class() -> None:
    meta = _make_metadata(classes=("NONE", "AF894FG", "AF894FH"))
    recognizer = PlateRecognizer(session=FakeOnnxSession([]), metadata=meta)

    assert recognizer.get_model_plates() == {"AF894FG", "AF894FH"}
