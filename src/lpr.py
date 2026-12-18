"""CPU-only custom ONNX neural network license plate classifier."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import structlog

from src.model_io import ModelMetadata, load_metadata, preprocess_frame

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class RecognitionResult:
    """Result of classifying a burst of camera frames."""

    plate: str | None
    confidence: float


_EMPTY_RESULT = RecognitionResult(plate=None, confidence=0.0)


def _softmax(logits: np.ndarray) -> np.ndarray | None:
    """Compute numerically stable 1D softmax probabilities, or None if logits are non-finite."""
    vec = np.asarray(logits, dtype=np.float32).reshape(-1)
    if vec.size == 0 or not np.all(np.isfinite(vec)):
        return None
    shifted = vec - float(np.max(vec))
    exps = np.exp(shifted)
    total = float(np.sum(exps))
    if total <= 0.0 or not np.isfinite(total):
        return None
    return (exps / total).astype(np.float32)


class PlateRecognizer:
    """Classifies camera bursts using a custom-trained ONNX model and exact DB validation."""

    def __init__(
        self,
        model_path: str | Path = "models/plate_classifier.onnx",
        metadata_path: str | Path = "models/plate_classifier.json",
        confidence_threshold: float | None = None,
        session: Any | None = None,
        metadata: ModelMetadata | None = None,
    ) -> None:
        if confidence_threshold is not None and not (0.0 <= confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be within [0.0, 1.0]")

        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.confidence_threshold = confidence_threshold
        self._session = session
        self._metadata = metadata
        self._input_name: str | None = None

    def recognize_burst(
        self,
        frames: Sequence[np.ndarray],
        valid_plates: Collection[str],
    ) -> RecognitionResult:
        """Classify a burst via softmax averaging and exact match against `valid_plates`."""
        if not frames:
            return _EMPTY_RESULT

        metadata = self._get_metadata()
        session, input_name = self._get_session()

        frame_probs: list[np.ndarray] = []
        for frame in frames:
            if frame is None or frame.size == 0:
                continue
            try:
                tensor = preprocess_frame(frame, metadata)
                raw_outputs = session.run(None, {input_name: tensor})
                probs = _softmax(raw_outputs[0])
                if probs is None:
                    logger.warning("lpr_non_finite_logits")
                    continue
                if probs.shape[0] != len(metadata.classes):
                    logger.warning(
                        "onnx_output_size_mismatch",
                        expected=len(metadata.classes),
                        actual=int(probs.shape[0]),
                    )
                    continue
                frame_probs.append(probs)
            except Exception as exc:
                logger.warning("lpr_frame_inference_failed", error=str(exc))

        if not frame_probs:
            return _EMPTY_RESULT

        mean_probs = np.mean(np.stack(frame_probs, axis=0), axis=0)
        best_idx = int(np.argmax(mean_probs))
        best_class = metadata.classes[best_idx]
        best_prob = float(mean_probs[best_idx])

        threshold = (
            self.confidence_threshold
            if self.confidence_threshold is not None
            else metadata.recommended_threshold
        )

        if best_class == metadata.none_class or best_prob < threshold:
            return RecognitionResult(plate=None, confidence=best_prob)

        if best_class not in valid_plates:
            logger.warning(
                "predicted_plate_not_in_valid_table",
                plate=best_class,
                confidence=best_prob,
            )
            return RecognitionResult(plate=None, confidence=best_prob)

        return RecognitionResult(plate=best_class, confidence=best_prob)

    def get_model_plates(self) -> set[str]:
        """Return the set of plate classes the ONNX model was trained to recognize."""
        metadata = self._get_metadata()
        return {cls for cls in metadata.classes if cls != metadata.none_class}

    def _get_metadata(self) -> ModelMetadata:
        if self._metadata is None:
            self._metadata = load_metadata(self.metadata_path)
        return self._metadata

    def _get_session(self) -> tuple[Any, str]:
        if self._session is None:
            logger.info("initializing_onnx_plate_classifier", model_path=str(self.model_path))
            self._session = ort.InferenceSession(
                str(self.model_path),
                providers=["CPUExecutionProvider"],
            )
        if self._input_name is None:
            self._input_name = str(self._session.get_inputs()[0].name)
        return self._session, self._input_name
