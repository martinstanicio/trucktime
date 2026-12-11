"""Unit tests for the resilient RTSP burst camera reader."""

from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import cv2
import numpy as np
import pytest

from trucktime.camera import RtspCameraReader


def _make_frame(value: int, shape: tuple[int, int, int] = (48, 64, 3)) -> np.ndarray:
    """Create a deterministic BGR test frame filled with a constant byte value."""
    return np.full(shape, value, dtype=np.uint8)


def test_capture_burst_returns_frames() -> None:
    frames = [_make_frame(10), _make_frame(20), _make_frame(30)]
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.grab.return_value = True
    cap.read.side_effect = [(True, f) for f in frames]

    with (
        patch("trucktime.camera.cv2.VideoCapture", return_value=cap) as vc_cls,
        patch("trucktime.camera.time.sleep") as sleep_mock,
    ):
        reader = RtspCameraReader(
            rtsp_url="rtsp://cam.local/stream",
            frames_per_scan=3,
            frame_interval_ms=300,
            flush_grabs=5,
        )
        result = reader.capture_burst()

    assert result is not None
    assert len(result) == 3
    for got, expected in zip(result, frames, strict=True):
        assert np.array_equal(got, expected)

    vc_cls.assert_called_once()
    assert vc_cls.call_args.args[0] == "rtsp://cam.local/stream"
    assert cap.grab.call_count == 5
    assert cap.read.call_count == 3
    assert sleep_mock.call_count == 2
    sleep_mock.assert_called_with(0.3)


def test_capture_burst_closes_capture_after_burst_and_sets_timeouts() -> None:
    burst1 = [_make_frame(1), _make_frame(2)]
    burst2 = [_make_frame(3), _make_frame(4)]
    cap1 = MagicMock()
    cap1.isOpened.return_value = True
    cap1.grab.return_value = True
    cap1.read.side_effect = [(True, f) for f in burst1]

    cap2 = MagicMock()
    cap2.isOpened.return_value = True
    cap2.grab.return_value = True
    cap2.read.side_effect = [(True, f) for f in burst2]

    with (
        patch("trucktime.camera.cv2.VideoCapture", side_effect=[cap1, cap2]) as vc_cls,
        patch("trucktime.camera.time.sleep"),
    ):
        reader = RtspCameraReader(
            rtsp_url="rtsp://cam.local/stream",
            frames_per_scan=2,
            frame_interval_ms=100,
            flush_grabs=2,
        )
        res1 = reader.capture_burst()
        cap1.release.assert_called_once()
        res2 = reader.capture_burst()
        cap2.release.assert_called_once()

    assert res1 is not None and res2 is not None
    assert vc_cls.call_count == 2
    assert cap1.grab.call_count == 2
    assert cap2.grab.call_count == 2

    expected_params: list[int] = []
    for prop_name, value in (
        ("CAP_PROP_OPEN_TIMEOUT_MSEC", 5000),
        ("CAP_PROP_READ_TIMEOUT_MSEC", 5000),
    ):
        prop_id = getattr(cv2, prop_name, None)
        if prop_id is not None:
            expected_params.extend([prop_id, value])
    assert expected_params
    expected_api = getattr(cv2, "CAP_FFMPEG", getattr(cv2, "CAP_ANY", 0))
    vc_cls.assert_has_calls(
        [
            call("rtsp://cam.local/stream", expected_api, expected_params),
            call("rtsp://cam.local/stream", expected_api, expected_params),
        ]
    )
    buffersize_prop = getattr(cv2, "CAP_PROP_BUFFERSIZE", None)
    if buffersize_prop is not None:
        cap1.set.assert_called_once_with(buffersize_prop, 1)


def test_capture_burst_returns_none_on_disconnect_and_backs_off() -> None:
    closed_cap = MagicMock()
    closed_cap.isOpened.return_value = False

    good_cap = MagicMock()
    good_cap.isOpened.return_value = True
    good_cap.grab.return_value = True
    good_cap.read.side_effect = [
        (True, _make_frame(1)),
        (True, _make_frame(2)),
        (True, _make_frame(3)),
        (True, _make_frame(4)),
    ]

    # Sequence of monotonic timestamps for backoff checks:
    # 1. t=100 -> open fails -> next_retry_at = 105 (5s)
    # 2. t=104 -> before 105, skips VideoCapture
    # 3. t=105 -> retry allowed, open fails -> next_retry_at = 115 (10s)
    # 4. t=115 -> retry allowed, open fails -> next_retry_at = 135 (20s, capped at 12s -> 127)
    # 5. t=126 -> before 127, skips VideoCapture
    # 6. t=127 -> retry allowed, succeeds & resets backoff
    # 7. Next failure after reset uses initial 5s delay again (t=200 -> 205)
    mono_times = [100.0, 100.0, 104.0, 105.0, 105.0, 115.0, 115.0, 126.0, 127.0, 200.0, 200.0]

    with (
        patch(
            "trucktime.camera.cv2.VideoCapture",
            side_effect=[closed_cap, closed_cap, closed_cap, good_cap, good_cap],
        ) as vc_cls,
        patch("trucktime.camera.time.monotonic", side_effect=mono_times),
        patch("trucktime.camera.time.sleep"),
    ):
        reader = RtspCameraReader(
            rtsp_url="rtsp://cam.local/stream",
            frames_per_scan=2,
            frame_interval_ms=100,
            retry_delay_s=5,
            max_retry_delay_s=12,
            flush_grabs=1,
        )

        # 1st fail -> 5s backoff (until 105)
        assert reader.capture_burst() is None
        assert closed_cap.release.call_count == 1
        assert vc_cls.call_count == 1

        # Before backoff expires -> does not open VideoCapture
        assert reader.capture_burst() is None
        assert vc_cls.call_count == 1

        # 2nd fail at t=105 -> 10s backoff (until 115)
        assert reader.capture_burst() is None
        assert closed_cap.release.call_count == 2
        assert vc_cls.call_count == 2

        # 3rd fail at t=115 -> 20s capped at 12s (until 127)
        assert reader.capture_burst() is None
        assert closed_cap.release.call_count == 3
        assert vc_cls.call_count == 3

        # t=126 < 127 -> still blocked by capped backoff
        assert reader.capture_burst() is None
        assert vc_cls.call_count == 3

        # t=127 -> succeeds, resets backoff
        frames = reader.capture_burst()
        assert frames is not None and len(frames) == 2
        assert vc_cls.call_count == 4

        # Simulate read() returning (False, None) mid-session: closes capture and restarts backoff at 5s
        good_cap.read.side_effect = [(True, _make_frame(5)), (False, None)]
        assert reader.capture_burst() is None
        assert good_cap.release.call_count == 2
        assert reader._next_retry_at == pytest.approx(205.0)


def test_capture_burst_detects_frozen_stream() -> None:
    same = _make_frame(42)
    frozen_cap = MagicMock()
    frozen_cap.isOpened.return_value = True
    frozen_cap.grab.return_value = True
    frozen_cap.read.side_effect = [
        (True, same.copy()),
        (True, same.copy()),
        (True, same.copy()),
    ]

    recovered_cap = MagicMock()
    recovered_cap.isOpened.return_value = True
    recovered_cap.grab.return_value = True
    recovered_cap.read.side_effect = [
        (True, _make_frame(1)),
        (True, _make_frame(2)),
        (True, _make_frame(3)),
    ]

    with (
        patch(
            "trucktime.camera.cv2.VideoCapture",
            side_effect=[frozen_cap, recovered_cap],
        ) as vc_cls,
        patch("trucktime.camera.time.sleep"),
    ):
        reader = RtspCameraReader(
            rtsp_url="rtsp://cam.local/stream",
            frames_per_scan=3,
            frame_interval_ms=100,
            flush_grabs=2,
        )

        # Byte-identical burst -> detected as frozen, capture released, returns None
        assert reader.capture_burst() is None
        frozen_cap.release.assert_called_once()

        # Next attempt immediately reconnects with a fresh VideoCapture and succeeds
        frames = reader.capture_burst()
        assert frames is not None and len(frames) == 3
        assert vc_cls.call_count == 2


def test_capture_burst_detects_frozen_stream_single_frame() -> None:
    frame_a = _make_frame(77)
    frame_b = _make_frame(88)

    cap1 = MagicMock()
    cap1.isOpened.return_value = True
    cap1.grab.return_value = True
    cap1.read.side_effect = [
        (True, frame_a.copy()),
        (True, frame_a.copy()),
    ]

    cap2 = MagicMock()
    cap2.isOpened.return_value = True
    cap2.grab.return_value = True
    cap2.read.side_effect = [(True, frame_a.copy())]

    cap3 = MagicMock()
    cap3.isOpened.return_value = True
    cap3.grab.return_value = True
    cap3.read.side_effect = [(True, frame_b.copy())]

    with (
        patch("trucktime.camera.cv2.VideoCapture", side_effect=[cap1, cap2, cap3]) as vc_cls,
        patch("trucktime.camera.time.sleep"),
    ):
        reader = RtspCameraReader(
            rtsp_url="rtsp://cam.local/stream",
            frames_per_scan=1,
            flush_grabs=1,
        )

        # First scan succeeds and closes capture
        first = reader.capture_burst()
        assert first is not None and len(first) == 1
        cap1.release.assert_called_once()

        # Second scan returns identical frame -> frozen -> closes capture and returns None
        assert reader.capture_burst() is None
        cap2.release.assert_called_once()

        # Reconnects and gets new frame -> succeeds
        third = reader.capture_burst()
        assert third is not None and len(third) == 1
        assert np.array_equal(third[0], frame_b)
        assert vc_cls.call_count == 3


def test_close_releases_capture() -> None:
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.grab.return_value = True
    cap.read.side_effect = [(True, _make_frame(1)), (True, _make_frame(2))]

    with (
        patch("trucktime.camera.cv2.VideoCapture", return_value=cap),
        patch("trucktime.camera.time.sleep"),
    ):
        reader = RtspCameraReader(rtsp_url="rtsp://cam.local/stream", frames_per_scan=2)
        assert reader.capture_burst() is not None

        reader.close()
        cap.release.assert_called_once()

        # Idempotent second close
        reader.close()
        cap.release.assert_called_once()


def test_capture_burst_returns_none_on_grab_failure() -> None:
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.grab.side_effect = [True, False]

    with (
        patch("trucktime.camera.cv2.VideoCapture", return_value=cap),
        patch("trucktime.camera.time.monotonic", side_effect=[50.0, 50.0]),
    ):
        reader = RtspCameraReader(
            rtsp_url="rtsp://cam.local/stream",
            retry_delay_s=5,
            max_retry_delay_s=60,
            flush_grabs=3,
        )
        assert reader.capture_burst() is None

    cap.release.assert_called_once()
    cap.read.assert_not_called()
    assert reader._next_retry_at == pytest.approx(55.0)


def test_capture_burst_handles_non_contiguous_frames() -> None:
    base = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
    sliced1 = base[:, ::2, :]  # non-contiguous view
    sliced2 = (base + 1)[:, ::2, :]

    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.grab.return_value = True
    cap.read.side_effect = [(True, sliced1), (True, sliced2)]

    with (
        patch("trucktime.camera.cv2.VideoCapture", return_value=cap),
        patch("trucktime.camera.time.sleep"),
    ):
        reader = RtspCameraReader(
            rtsp_url="rtsp://cam.local/stream",
            frames_per_scan=2,
            flush_grabs=0,
        )
        result = reader.capture_burst()

    assert result is not None
    assert len(result) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rtsp_url": ""},
        {"rtsp_url": "rtsp://cam.local/stream", "frames_per_scan": 0},
        {"rtsp_url": "rtsp://cam.local/stream", "frame_interval_ms": -1},
        {"rtsp_url": "rtsp://cam.local/stream", "retry_delay_s": 0},
        {"rtsp_url": "rtsp://cam.local/stream", "retry_delay_s": 10, "max_retry_delay_s": 5},
        {"rtsp_url": "rtsp://cam.local/stream", "flush_grabs": -1},
    ],
)
def test_init_rejects_invalid_parameters(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        RtspCameraReader(**kwargs)  # type: ignore[arg-type]

