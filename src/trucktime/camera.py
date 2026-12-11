"""Resilient RTSP burst camera reader with reconnect backoff and freeze detection."""

from __future__ import annotations

import hashlib
import time

import cv2
import numpy as np
import structlog

logger = structlog.get_logger(__name__)


def _hash_frame(frame: np.ndarray) -> bytes:
    """Compute a fast blake2b digest over the raw frame buffer."""
    contiguous = np.ascontiguousarray(frame)
    return hashlib.blake2b(contiguous, digest_size=16).digest()


class RtspCameraReader:
    """Captures short bursts of fresh frames from an RTSP stream with resilience."""

    def __init__(
        self,
        rtsp_url: str,
        frames_per_scan: int = 3,
        frame_interval_ms: int = 300,
        retry_delay_s: int = 5,
        max_retry_delay_s: int = 60,
        flush_grabs: int = 5,
    ) -> None:
        if not rtsp_url:
            raise ValueError("rtsp_url must not be empty")
        if frames_per_scan <= 0:
            raise ValueError("frames_per_scan must be greater than 0")
        if frame_interval_ms < 0:
            raise ValueError("frame_interval_ms must be >= 0")
        if retry_delay_s <= 0:
            raise ValueError("retry_delay_s must be greater than 0")
        if max_retry_delay_s < retry_delay_s:
            raise ValueError("max_retry_delay_s must be >= retry_delay_s")
        if flush_grabs < 0:
            raise ValueError("flush_grabs must be >= 0")

        self.rtsp_url = rtsp_url
        self.frames_per_scan = frames_per_scan
        self.frame_interval_ms = frame_interval_ms
        self.retry_delay_s = retry_delay_s
        self.max_retry_delay_s = max_retry_delay_s
        self.flush_grabs = flush_grabs

        self._cap: cv2.VideoCapture | None = None
        self._consecutive_failures: int = 0
        self._next_retry_at: float = 0.0
        self._last_frame_hash: bytes | None = None

    def capture_burst(self) -> list[np.ndarray] | None:
        """Capture a burst of frames, returning None if unreachable or frozen."""
        cap = self._ensure_capture()
        if cap is None:
            return None

        if not self._flush_stale_frames(cap):
            self._record_failure("grab_failed")
            return None

        frames = self._read_burst(cap)
        if frames is None:
            self._record_failure("read_failed")
            return None

        hashes = [_hash_frame(frame) for frame in frames]
        if self._is_frozen(hashes):
            logger.warning("rtsp_stream_frozen", frames_per_scan=self.frames_per_scan)
            self.close()
            return None

        self._consecutive_failures = 0
        self._next_retry_at = 0.0
        self._last_frame_hash = hashes[-1]
        self.close()
        return frames

    def close(self) -> None:
        """Release the underlying VideoCapture handle if open."""
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def _ensure_capture(self) -> cv2.VideoCapture | None:
        if self._cap is not None:
            if self._cap.isOpened():
                return self._cap
            self._record_failure("capture_closed")
            return None

        if time.monotonic() < self._next_retry_at:
            return None

        params: list[int] = []
        for prop_name, value in (
            ("CAP_PROP_OPEN_TIMEOUT_MSEC", 5000),
            ("CAP_PROP_READ_TIMEOUT_MSEC", 5000),
        ):
            prop_id = getattr(cv2, prop_name, None)
            if prop_id is not None:
                params.extend([prop_id, value])

        if params:
            api_pref = getattr(cv2, "CAP_FFMPEG", getattr(cv2, "CAP_ANY", 0))
            cap = cv2.VideoCapture(self.rtsp_url, api_pref, params)
        else:
            cap = cv2.VideoCapture(self.rtsp_url)

        self._cap = cap
        if not cap.isOpened():
            self._record_failure("open_failed")
            return None

        buffersize_prop = getattr(cv2, "CAP_PROP_BUFFERSIZE", None)
        if buffersize_prop is not None:
            cap.set(buffersize_prop, 1)
        return cap

    def _flush_stale_frames(self, cap: cv2.VideoCapture) -> bool:
        for _ in range(self.flush_grabs):
            if not cap.grab():
                return False
        return True

    def _read_burst(self, cap: cv2.VideoCapture) -> list[np.ndarray] | None:
        frames: list[np.ndarray] = []
        interval_s = self.frame_interval_ms / 1000.0
        for idx in range(self.frames_per_scan):
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                return None
            frames.append(frame)
            if idx < self.frames_per_scan - 1 and interval_s > 0:
                time.sleep(interval_s)
        return frames

    def _is_frozen(self, hashes: list[bytes]) -> bool:
        if self.frames_per_scan >= 2:
            return len(set(hashes)) == 1
        return self._last_frame_hash is not None and hashes[0] == self._last_frame_hash

    def _record_failure(self, reason: str) -> None:
        self.close()
        self._consecutive_failures += 1
        delay = min(
            self.retry_delay_s * (2 ** (self._consecutive_failures - 1)),
            self.max_retry_delay_s,
        )
        self._next_retry_at = time.monotonic() + delay
        logger.warning(
            "rtsp_capture_failed",
            reason=reason,
            consecutive_failures=self._consecutive_failures,
            retry_delay_s=delay,
        )
