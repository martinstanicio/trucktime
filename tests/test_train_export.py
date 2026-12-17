"""Unit tests for ONNX export helper compatibility with PyTorch >= 2.9."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.train import _export_to_onnx


def test_export_to_onnx_passes_dynamo_false_when_supported(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def fake_export(
        model: Any,
        args: Any,
        f: str,
        *,
        input_names: list[str],
        output_names: list[str],
        dynamic_axes: dict[str, Any],
        opset_version: int,
        dynamo: bool = True,
    ) -> None:
        captured["f"] = f
        captured["opset_version"] = opset_version
        captured["dynamo"] = dynamo
        captured["dynamic_axes"] = dynamic_axes

    fake_torch = SimpleNamespace(onnx=SimpleNamespace(export=fake_export))
    out_path = tmp_path / "plate_classifier.onnx"

    _export_to_onnx(fake_torch, object(), object(), out_path)

    assert captured["f"] == str(out_path)
    assert captured["opset_version"] == 17
    assert captured["dynamo"] is False
    assert "input" in captured["dynamic_axes"]
