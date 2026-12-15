"""Main service loop, logging setup, and dependency wiring for src."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import structlog

from src.camera import RtspCameraReader
from src.config import Settings
from src.lpr import PlateRecognizer
from src.repository import DispatchRepository, SqlServerRepository
from src.state_machine import TruckStateMachine

logger = structlog.get_logger(__name__)


def configure_logging(log_level: str = "INFO") -> None:
    """Configure stdlib logging and structlog for console/service output."""
    numeric_level = logging.getLevelNamesMapping().get(log_level.strip().upper())
    if numeric_level is None:
        raise ValueError(f"Invalid log_level {log_level!r}")

    logging.basicConfig(
        format="%(message)s",
        level=numeric_level,
        force=True,
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso", utc=False),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )


def _wait_interruptible(
    event: threading.Event,
    total_seconds: int | float,
    chunk_seconds: float = 0.5,
) -> bool:
    """Wait in short chunks so Windows Python processes Ctrl+C/SIGINT promptly."""
    remaining = float(total_seconds)
    while remaining > 0:
        step = min(chunk_seconds, remaining)
        if event.wait(timeout=step):
            return True
        remaining -= step
    return event.is_set()


class TruckTimeService:
    """Coordinates camera burst capture, LPR recognition, and dispatch state transitions."""

    def __init__(
        self,
        settings: Settings,
        repo: DispatchRepository,
        camera: RtspCameraReader,
        recognizer: PlateRecognizer,
        state_machine: TruckStateMachine | None = None,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.camera = camera
        self.recognizer = recognizer
        self.state_machine = (
            state_machine
            if state_machine is not None
            else TruckStateMachine(
                repo=repo,
                confirmation_seconds=settings.confirmation_seconds,
            )
        )

    def run_once(self, now: datetime | None = None) -> None:
        """Execute a single capture, recognize, and state-transition scan cycle."""
        scan_time = now if now is not None else datetime.now()
        frames = self.camera.capture_burst()
        if frames is None:
            logger.warning(
                "camera_unavailable_skipping_scan",
                scan_time=scan_time.isoformat(),
            )
            return

        known_plates = self.repo.get_known_plates()
        result = self.recognizer.recognize_burst(frames, known_plates)
        if self.settings.log_level.strip().upper() == "DEBUG":
            self._save_debug_image(frames, scan_time, result.plate)
        self.state_machine.process_scan(
            result.plate,
            scan_time,
            is_high_confidence=result.is_high_confidence,
        )
        logger.info(
            "scan_completed",
            plate=result.plate,
            is_high_confidence=result.is_high_confidence,
            used_fuzzy_match=result.used_fuzzy_match,
        )

    def _save_debug_image(
        self,
        frames: Sequence[np.ndarray],
        scan_time: datetime,
        plate: str | None,
    ) -> None:
        """Save the representative scan frame when running in DEBUG mode."""
        if not frames:
            return
        timestamp = scan_time.strftime("%Y%m%d%H%M%S")
        stem = f"{timestamp}-{plate}" if plate else timestamp
        output_dir = Path(self.settings.debug_images_dir)
        output_path = output_dir / f"{stem}.jpg"
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(output_path), frames[0]):
                logger.warning("debug_image_write_failed", path=str(output_path))
        except Exception:
            logger.warning("debug_image_save_error", path=str(output_path), exc_info=True)

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        """Run periodic scan cycles until `stop_event` is set, then close resources."""
        event = stop_event if stop_event is not None else threading.Event()
        logger.info(
            "trucktime_service_started",
            scan_interval_seconds=self.settings.scan_interval_seconds,
            confirmation_seconds=self.settings.confirmation_seconds,
        )
        try:
            while not event.is_set():
                try:
                    self.run_once()
                except Exception:
                    logger.error("scan_cycle_failed", exc_info=True)
                if _wait_interruptible(event, self.settings.scan_interval_seconds):
                    break
        except KeyboardInterrupt:
            event.set()
        finally:
            self.close()
            logger.info("trucktime_service_stopped")

    def close(self) -> None:
        """Release camera and repository resources cleanly."""
        for resource_name, resource in (("camera", self.camera), ("repo", self.repo)):
            close_fn = getattr(resource, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    logger.warning(
                        "resource_close_failed",
                        resource=resource_name,
                        exc_info=True,
                    )


def build_service(settings: Settings | None = None) -> TruckTimeService:
    """Construct a fully wired `TruckTimeService` from runtime settings."""
    resolved = settings if settings is not None else Settings()
    repo = SqlServerRepository(
        connection_str=resolved.sql_connection_str,
        dispatch_table=resolved.dispatch_table_name,
        known_plates_table=resolved.known_plates_table_name,
    )
    camera = RtspCameraReader(
        rtsp_url=resolved.rtsp_url,
        frames_per_scan=resolved.frames_per_scan,
        frame_interval_ms=resolved.frame_capture_interval_ms,
        retry_delay_s=resolved.rtsp_retry_delay_seconds,
        max_retry_delay_s=resolved.rtsp_max_retry_delay_seconds,
    )
    recognizer = PlateRecognizer(
        high_conf=resolved.ocr_high_confidence,
        medium_conf=resolved.ocr_medium_confidence,
        max_fuzzy_distance=resolved.max_fuzzy_distance,
        detector_model=resolved.detector_model,
    )
    state_machine = TruckStateMachine(
        repo=repo,
        confirmation_seconds=resolved.confirmation_seconds,
    )
    return TruckTimeService(
        settings=resolved,
        repo=repo,
        camera=camera,
        recognizer=recognizer,
        state_machine=state_machine,
    )
