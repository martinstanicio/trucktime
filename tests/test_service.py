"""Unit tests for TruckTimeService loop, wiring, logging, and CLI entrypoint."""

from __future__ import annotations

import logging
import signal
import threading
from datetime import datetime
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.config import Settings
from src.lpr import RecognitionResult
from src.service import TruckTimeService, _wait_interruptible, build_service, configure_logging


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "rtsp_url": "rtsp://cam.local/stream",
        "sql_connection_str": (
            "Driver={ODBC Driver 18 for SQL Server};Server=localhost;Database=trucktime;"
        ),
        "scan_interval_seconds": 60,
        "confirmation_seconds": 900,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_frame(value: int = 1) -> np.ndarray:
    return np.full((16, 16, 3), value, dtype=np.uint8)


def test_run_once_skips_state_machine_when_camera_returns_none() -> None:
    settings = _make_settings()
    repo = MagicMock()
    camera = MagicMock()
    camera.capture_burst.return_value = None
    recognizer = MagicMock()
    state_machine = MagicMock()

    service = TruckTimeService(
        settings=settings,
        repo=repo,
        camera=camera,
        recognizer=recognizer,
        state_machine=state_machine,
    )
    service.run_once(now=datetime(2026, 5, 1, 10, 0, 0))

    camera.capture_burst.assert_called_once_with()
    repo.get_valid_plates.assert_not_called()
    recognizer.recognize_burst.assert_not_called()
    state_machine.process_scan.assert_not_called()


def test_run_once_passes_recognized_plate_to_state_machine() -> None:
    settings = _make_settings()
    frames = [_make_frame(1), _make_frame(2)]
    now = datetime(2026, 5, 1, 10, 5, 0)

    repo = MagicMock()
    repo.get_valid_plates.return_value = {"AF894FG"}
    camera = MagicMock()
    camera.capture_burst.return_value = frames
    recognizer = MagicMock()
    recognizer.recognize_burst.return_value = RecognitionResult(
        plate="AF894FG",
        confidence=0.96,
    )
    state_machine = MagicMock()

    service = TruckTimeService(
        settings=settings,
        repo=repo,
        camera=camera,
        recognizer=recognizer,
        state_machine=state_machine,
    )
    service.run_once(now=now)

    repo.get_valid_plates.assert_called_once_with()
    recognizer.recognize_burst.assert_called_once_with(frames, {"AF894FG"})
    state_machine.process_scan.assert_called_once_with("AF894FG", now)


def test_run_once_passes_none_when_no_plate_detected() -> None:
    settings = _make_settings()
    frames = [_make_frame(1)]
    now = datetime(2026, 5, 1, 10, 10, 0)

    repo = MagicMock()
    repo.get_valid_plates.return_value = set()
    camera = MagicMock()
    camera.capture_burst.return_value = frames
    recognizer = MagicMock()
    recognizer.recognize_burst.return_value = RecognitionResult(
        plate=None,
        confidence=0.88,
    )
    state_machine = MagicMock()

    service = TruckTimeService(
        settings=settings,
        repo=repo,
        camera=camera,
        recognizer=recognizer,
        state_machine=state_machine,
    )
    service.run_once(now=now)

    repo.get_valid_plates.assert_called_once_with()
    recognizer.recognize_burst.assert_called_once_with(frames, set())
    state_machine.process_scan.assert_called_once_with(None, now)


def test_run_forever_stops_on_event_and_closes_resources() -> None:
    settings = _make_settings(scan_interval_seconds=30)
    repo = MagicMock()
    camera = MagicMock()
    recognizer = MagicMock()
    state_machine = MagicMock()
    stop_event = threading.Event()

    def _capture_and_stop() -> None:
        stop_event.set()
        return None

    camera.capture_burst.side_effect = _capture_and_stop

    service = TruckTimeService(
        settings=settings,
        repo=repo,
        camera=camera,
        recognizer=recognizer,
        state_machine=state_machine,
    )
    service.run_forever(stop_event=stop_event)

    camera.capture_burst.assert_called_once_with()
    camera.close.assert_called_once_with()
    repo.close.assert_called_once_with()


def test_run_forever_catches_scan_exception_and_continues_until_stopped() -> None:
    settings = _make_settings(scan_interval_seconds=1)
    repo = MagicMock()
    camera = MagicMock()
    recognizer = MagicMock()
    state_machine = MagicMock()
    stop_event = threading.Event()

    calls = 0

    def _flaky_capture() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient db or capture error")
        stop_event.set()
        return None

    camera.capture_burst.side_effect = _flaky_capture

    service = TruckTimeService(
        settings=settings,
        repo=repo,
        camera=camera,
        recognizer=recognizer,
        state_machine=state_machine,
    )
    with patch.object(stop_event, "wait", side_effect=lambda timeout: stop_event.is_set()):
        service.run_forever(stop_event=stop_event)

    assert calls == 2
    camera.close.assert_called_once_with()
    repo.close.assert_called_once_with()


def test_build_service_wires_components_from_settings() -> None:
    settings = _make_settings(
        dispatch_table_name="custom_dispatch",
        plates_table_name="custom_plates",
        confirmation_seconds=1200,
        frames_per_scan=5,
        frame_capture_interval_ms=250,
        rtsp_retry_delay_seconds=3,
        rtsp_max_retry_delay_seconds=30,
        model_path="custom/model.onnx",
        model_metadata_path="custom/model.json",
        model_confidence_threshold=0.8,
    )
    with (
        patch("src.service.SqlServerRepository") as repo_cls,
        patch("src.service.RtspCameraReader") as cam_cls,
        patch("src.service.PlateRecognizer") as rec_cls,
        patch("src.service.TruckStateMachine") as sm_cls,
    ):
        service = build_service(settings)

    repo_cls.assert_called_once_with(
        connection_str=settings.sql_connection_str,
        dispatch_table="custom_dispatch",
        plates_table="custom_plates",
    )
    cam_cls.assert_called_once_with(
        rtsp_url=settings.rtsp_url,
        frames_per_scan=5,
        frame_interval_ms=250,
        retry_delay_s=3,
        max_retry_delay_s=30,
    )
    rec_cls.assert_called_once_with(
        model_path="custom/model.onnx",
        metadata_path="custom/model.json",
        confidence_threshold=0.8,
    )
    sm_cls.assert_called_once_with(
        repo=repo_cls.return_value,
        confirmation_seconds=1200,
    )
    assert service.settings is settings


def test_configure_logging_sets_root_level() -> None:
    configure_logging("DEBUG")
    assert logging.getLogger().level == logging.DEBUG
    configure_logging("INFO")
    assert logging.getLogger().level == logging.INFO


def test_configure_logging_attaches_timed_rotating_file_handler(tmp_path) -> None:
    from logging.handlers import TimedRotatingFileHandler

    log_path = tmp_path / "logs" / "trucktime.log"
    try:
        configure_logging("INFO", log_file=str(log_path), log_retention_days=7)
        root_handlers = logging.getLogger().handlers
        file_handlers = [h for h in root_handlers if isinstance(h, TimedRotatingFileHandler)]
        assert len(file_handlers) == 1
        assert file_handlers[0].backupCount == 7

        logging.getLogger("test.rotating").info("rotating_log_check")
        for h in file_handlers:
            h.flush()

        content = log_path.read_text(encoding="utf-8")
        assert "rotating_log_check" in content
        assert "\x1b[" not in content
    finally:
        configure_logging("INFO")


def test_main_registers_signals_and_runs_service(monkeypatch) -> None:
    from src.__main__ import main

    settings = _make_settings(log_level="WARNING")
    fake_service = MagicMock()
    registered_signals: list[int] = []

    def _fake_signal(sig: int, handler: object) -> None:
        registered_signals.append(sig)
        # Immediately invoke the handler on SIGINT to verify it sets stop_event
        if sig == signal.SIGINT and callable(handler):
            handler(sig, None)

    monkeypatch.setattr("src.__main__.Settings", lambda: settings)
    with (
        patch("src.__main__.configure_logging") as log_mock,
        patch("src.__main__.build_service", return_value=fake_service) as build_mock,
        patch("src.__main__.signal.signal", side_effect=_fake_signal),
    ):
        main()

    log_mock.assert_called_once_with("WARNING", log_file=None, log_retention_days=14)
    build_mock.assert_called_once_with(settings)
    assert signal.SIGINT in registered_signals
    assert signal.SIGTERM in registered_signals
    if hasattr(signal, "SIGBREAK"):
        assert signal.SIGBREAK in registered_signals
    fake_service.run_forever.assert_called_once()
    passed_event = fake_service.run_forever.call_args.args[0]
    assert isinstance(passed_event, threading.Event)
    assert passed_event.is_set()


def test_wait_interruptible_uses_short_chunks() -> None:
    event = threading.Event()
    timeouts: list[float] = []

    def _fake_wait(timeout: float | None = None) -> bool:
        assert timeout is not None
        timeouts.append(timeout)
        return False

    with patch.object(event, "wait", side_effect=_fake_wait):
        assert _wait_interruptible(event, total_seconds=1.2, chunk_seconds=0.5) is False

    assert timeouts == [0.5, 0.5, pytest.approx(0.2)]


def test_run_forever_closes_resources_on_keyboard_interrupt() -> None:
    settings = _make_settings(scan_interval_seconds=60)
    repo = MagicMock()
    camera = MagicMock()
    camera.capture_burst.return_value = None
    recognizer = MagicMock()
    state_machine = MagicMock()
    stop_event = threading.Event()

    service = TruckTimeService(
        settings=settings,
        repo=repo,
        camera=camera,
        recognizer=recognizer,
        state_machine=state_machine,
    )
    with patch.object(stop_event, "wait", side_effect=KeyboardInterrupt):
        service.run_forever(stop_event=stop_event)

    assert stop_event.is_set()
    camera.close.assert_called_once_with()
    repo.close.assert_called_once_with()


def test_run_once_saves_debug_image_with_plate_when_debug_enabled(tmp_path) -> None:
    settings = _make_settings(log_level="DEBUG", debug_images_dir=str(tmp_path))
    repo = MagicMock()
    repo.get_valid_plates.return_value = {"AF894FG"}
    camera = MagicMock()
    camera.capture_burst.return_value = [_make_frame(99)]
    recognizer = MagicMock()
    recognizer.recognize_burst.return_value = RecognitionResult(
        plate="AF894FG",
        confidence=0.95,
    )
    state_machine = MagicMock()
    scan_time = datetime(2026, 12, 15, 8, 13, 22)

    service = TruckTimeService(
        settings=settings,
        repo=repo,
        camera=camera,
        recognizer=recognizer,
        state_machine=state_machine,
    )
    service.run_once(now=scan_time)

    expected_file = tmp_path / "20261215081322-AF894FG.jpg"
    assert expected_file.exists()


def test_run_once_saves_debug_image_without_plate_when_none_detected(tmp_path) -> None:
    settings = _make_settings(log_level="debug", debug_images_dir=str(tmp_path))
    repo = MagicMock()
    repo.get_valid_plates.return_value = set()
    camera = MagicMock()
    camera.capture_burst.return_value = [_make_frame(42)]
    recognizer = MagicMock()
    recognizer.recognize_burst.return_value = RecognitionResult(
        plate=None,
        confidence=0.91,
    )
    state_machine = MagicMock()
    scan_time = datetime(2026, 12, 15, 8, 13, 22)

    service = TruckTimeService(
        settings=settings,
        repo=repo,
        camera=camera,
        recognizer=recognizer,
        state_machine=state_machine,
    )
    service.run_once(now=scan_time)

    expected_file = tmp_path / "20261215081322.jpg"
    assert expected_file.exists()


def test_run_once_does_not_save_debug_image_when_info_level(tmp_path) -> None:
    settings = _make_settings(log_level="INFO", debug_images_dir=str(tmp_path))
    repo = MagicMock()
    repo.get_valid_plates.return_value = {"AF894FG"}
    camera = MagicMock()
    camera.capture_burst.return_value = [_make_frame(10)]
    recognizer = MagicMock()
    recognizer.recognize_burst.return_value = RecognitionResult(
        plate="AF894FG",
        confidence=0.95,
    )
    state_machine = MagicMock()

    service = TruckTimeService(
        settings=settings,
        repo=repo,
        camera=camera,
        recognizer=recognizer,
        state_machine=state_machine,
    )
    service.run_once(now=datetime(2026, 12, 15, 8, 13, 22))

    assert list(tmp_path.iterdir()) == []


def test_run_once_warns_when_model_and_db_plates_mismatch() -> None:
    settings = _make_settings()
    repo = MagicMock()
    repo.get_valid_plates.return_value = {"AF894FG", "AF894FM"}
    camera = MagicMock()
    camera.capture_burst.return_value = [_make_frame(1)]
    recognizer = MagicMock()
    recognizer.get_model_plates.return_value = {"AF894FG", "AF894FH"}
    recognizer.recognize_burst.return_value = RecognitionResult(plate="AF894FG", confidence=0.98)
    state_machine = MagicMock()

    service = TruckTimeService(
        settings=settings,
        repo=repo,
        camera=camera,
        recognizer=recognizer,
        state_machine=state_machine,
    )
    with patch("src.service.logger") as mock_logger:
        service.run_once(now=datetime(2026, 12, 18, 10, 0, 0))
        service.run_once(now=datetime(2026, 12, 18, 10, 1, 0))

    mock_logger.warning.assert_called_once_with(
        "model_db_plates_mismatch",
        missing_in_model=["AF894FM"],
        extra_in_model=["AF894FH"],
    )
