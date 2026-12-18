"""Main service loop, logging setup, and dependency wiring for src."""

from __future__ import annotations

import logging
import logging.handlers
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


def configure_logging(
    log_level: str = "INFO",
    log_file: str | None = None,
    log_retention_days: int = 14,
) -> None:
    """Configure stdlib logging (console + optional daily rotating file) and structlog."""
    numeric_level = logging.getLevelNamesMapping().get(log_level.strip().upper())
    if numeric_level is None:
        raise ValueError(f"Invalid log_level {log_level!r}")
    if log_retention_days < 1:
        raise ValueError("log_retention_days must be >= 1")

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.handlers.TimedRotatingFileHandler(
                filename=str(log_path),
                when="midnight",
                interval=1,
                backupCount=log_retention_days,
                encoding="utf-8",
            )
        )

    logging.basicConfig(
        format="%(message)s",
        level=numeric_level,
        handlers=handlers,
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
            structlog.dev.ConsoleRenderer(colors=log_file is None),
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
        self._last_plate_mismatch: tuple[tuple[str, ...], tuple[str, ...]] | None = None

    def _check_model_db_sync(self, valid_plates: set[str]) -> None:
        """Log a warning whenever trained model classes and `dbo.patentes` diverge."""
        get_model_plates = getattr(self.recognizer, "get_model_plates", None)
        if not callable(get_model_plates):
            return
        try:
            raw_plates = get_model_plates()
        except Exception as exc:
            logger.warning("model_plates_check_failed", error=str(exc))
            return
        if not isinstance(raw_plates, (set, frozenset, list, tuple)):
            return
        model_plates = set(raw_plates)
        missing_in_model = tuple(sorted(valid_plates - model_plates))
        extra_in_model = tuple(sorted(model_plates - valid_plates))
        mismatch = (missing_in_model, extra_in_model)
        if not missing_in_model and not extra_in_model:
            self._last_plate_mismatch = None
            return
        if mismatch != self._last_plate_mismatch:
            self._last_plate_mismatch = mismatch
            logger.warning(
                "model_db_plates_mismatch",
                missing_in_model=list(missing_in_model),
                extra_in_model=list(extra_in_model),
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

        valid_plates = self.repo.get_valid_plates()
        self._check_model_db_sync(valid_plates)
        result = self.recognizer.recognize_burst(frames, valid_plates)
        if self.settings.log_level.strip().upper() == "DEBUG":
            self._save_debug_image(frames, scan_time, result.plate)
        self.state_machine.process_scan(result.plate, scan_time)
        logger.info(
            "scan_completed",
            plate=result.plate,
            confidence=round(result.confidence, 4),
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
        plates_table=resolved.plates_table_name,
    )
    camera = RtspCameraReader(
        rtsp_url=resolved.rtsp_url,
        frames_per_scan=resolved.frames_per_scan,
        frame_interval_ms=resolved.frame_capture_interval_ms,
        retry_delay_s=resolved.rtsp_retry_delay_seconds,
        max_retry_delay_s=resolved.rtsp_max_retry_delay_seconds,
    )
    recognizer = PlateRecognizer(
        model_path=resolved.model_path,
        metadata_path=resolved.model_metadata_path,
        confidence_threshold=resolved.model_confidence_threshold,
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
