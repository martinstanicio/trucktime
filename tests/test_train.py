"""Smoke tests for PyTorch training and ONNX export (skipped when torch is not installed)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")

from src.lpr import PlateRecognizer
from src.train import TrainConfig, train_and_export


def test_train_and_export_smoke_creates_verified_onnx_and_metadata(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "models"
    data_dir.mkdir()

    base = datetime(2026, 12, 17, 8, 0, 0)
    class_colors = {
        None: (20, 20, 20),
        "AF894FG": (20, 20, 220),
        "AF894FH": (220, 20, 20),
    }

    for plate, bgr in class_colors.items():
        for session_idx in range(2):
            for frame_idx in range(3):
                ts = base + timedelta(hours=session_idx * 2, minutes=frame_idx)
                stamp = ts.strftime("%Y%m%d%H%M%S")
                name = f"{stamp}-{plate}.jpg" if plate else f"{stamp}.jpg"
                img = np.full((36, 64, 3), bgr, dtype=np.uint8)
                assert cv2.imwrite(str(data_dir / name), img)

    config = TrainConfig(
        data_dir=data_dir,
        output_dir=out_dir,
        architecture="mobilenet_v3_small",
        input_width=64,
        input_height=36,
        phase1_epochs=1,
        phase2_epochs=1,
        batch_size=4,
        pretrained=False,
    )
    metadata = train_and_export(config)

    onnx_path = out_dir / "plate_classifier.onnx"
    meta_path = out_dir / "plate_classifier.json"
    assert onnx_path.exists()
    assert meta_path.exists()
    assert set(metadata.classes) == {"NONE", "AF894FG", "AF894FH"}

    recognizer = PlateRecognizer(model_path=onnx_path, metadata_path=meta_path)
    sample_frame = np.full((36, 64, 3), (20, 20, 220), dtype=np.uint8)
    result = recognizer.recognize_burst([sample_frame], {"AF894FG", "AF894FH"})
    assert result.plate in {None, "AF894FG", "AF894FH"}
    assert 0.0 <= result.confidence <= 1.0
