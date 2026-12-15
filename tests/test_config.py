import pytest
from pydantic import ValidationError

from src.config import Settings


def test_settings_defaults(monkeypatch):
    monkeypatch.setenv("RTSP_URL", "rtsp://cam/stream")
    monkeypatch.setenv(
        "SQL_CONNECTION_STR",
        "Driver={ODBC Driver 18 for SQL Server};Server=localhost;Database=trucktime;",
    )
    s = Settings(_env_file=None)
    assert s.dispatch_table_name == "despachos_camiones"
    assert s.known_plates_table_name == "patentes_conocidas"
    assert s.scan_interval_seconds == 60
    assert s.confirmation_seconds == 900
    assert s.frames_per_scan == 3
    assert s.frame_capture_interval_ms == 300
    assert s.ocr_high_confidence == 0.85
    assert s.ocr_medium_confidence == 0.55
    assert s.max_fuzzy_distance == 1
    assert s.detector_model == "yolo-v9-s-608-license-plate-end2end"
    assert s.rtsp_retry_delay_seconds == 5
    assert s.rtsp_max_retry_delay_seconds == 60
    assert s.log_level == "INFO"
    assert s.debug_images_dir == "out"


def test_settings_override_from_env(monkeypatch):
    monkeypatch.setenv("RTSP_URL", "rtsp://cam/stream")
    monkeypatch.setenv("SQL_CONNECTION_STR", "Driver=ODBC;Server=localhost;")
    monkeypatch.setenv("SCAN_INTERVAL_SECONDS", "30")
    monkeypatch.setenv("CONFIRMATION_SECONDS", "600")
    s = Settings(_env_file=None)
    assert s.scan_interval_seconds == 30
    assert s.confirmation_seconds == 600


@pytest.mark.parametrize(
    ("env_var", "value"),
    [
        ("SCAN_INTERVAL_SECONDS", "0"),
        ("CONFIRMATION_SECONDS", "-5"),
        ("FRAMES_PER_SCAN", "0"),
        ("FRAME_CAPTURE_INTERVAL_MS", "0"),
        ("OCR_HIGH_CONFIDENCE", "1.1"),
        ("OCR_MEDIUM_CONFIDENCE", "-0.1"),
        ("OCR_MEDIUM_CONFIDENCE", "0.85"),
        ("OCR_MEDIUM_CONFIDENCE", "0.90"),
        ("MAX_FUZZY_DISTANCE", "-1"),
        ("RTSP_RETRY_DELAY_SECONDS", "0"),
        ("RTSP_MAX_RETRY_DELAY_SECONDS", "2"),
    ],
)
def test_settings_validation_rejects_invalid_bounds(monkeypatch, env_var, value):
    monkeypatch.setenv("RTSP_URL", "rtsp://cam/stream")
    monkeypatch.setenv("SQL_CONNECTION_STR", "Driver=ODBC;Server=localhost;")
    monkeypatch.setenv(env_var, value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
