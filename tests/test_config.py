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
    assert s.plates_table_name == "patentes"
    assert s.scan_interval_seconds == 60
    assert s.confirmation_seconds == 900
    assert s.frames_per_scan == 3
    assert s.frame_capture_interval_ms == 300
    assert s.model_path == "models/plate_classifier.onnx"
    assert s.model_metadata_path == "models/plate_classifier.json"
    assert s.model_confidence_threshold is None
    assert s.rtsp_retry_delay_seconds == 5
    assert s.rtsp_max_retry_delay_seconds == 60
    assert s.log_level == "INFO"
    assert s.log_file is None
    assert s.log_retention_days == 14
    assert s.debug_images_dir == "out"
    assert s.dashboard_host == "127.0.0.1"
    assert s.dashboard_port == 11702
    assert s.dashboard_poll_seconds == 10
    assert s.config_table_name == "TruckTime"


def test_settings_override_from_env(monkeypatch):
    monkeypatch.setenv("RTSP_URL", "rtsp://cam/stream")
    monkeypatch.setenv("SQL_CONNECTION_STR", "Driver=ODBC;Server=localhost;")
    monkeypatch.setenv("PLATES_TABLE_NAME", "patentes_flota")
    monkeypatch.setenv("SCAN_INTERVAL_SECONDS", "30")
    monkeypatch.setenv("CONFIRMATION_SECONDS", "600")
    monkeypatch.setenv("MODEL_PATH", "custom/model.onnx")
    monkeypatch.setenv("MODEL_METADATA_PATH", "custom/model.json")
    monkeypatch.setenv("MODEL_CONFIDENCE_THRESHOLD", "0.82")
    monkeypatch.setenv("LOG_FILE", "logs/trucktime.log")
    monkeypatch.setenv("LOG_RETENTION_DAYS", "30")
    monkeypatch.setenv("DASHBOARD_HOST", "0.0.0.0")
    monkeypatch.setenv("DASHBOARD_PORT", "8080")
    monkeypatch.setenv("DASHBOARD_POLL_SECONDS", "5")
    monkeypatch.setenv("CONFIG_TABLE_NAME", "TruckTimeCfg")
    s = Settings(_env_file=None)
    assert s.plates_table_name == "patentes_flota"
    assert s.scan_interval_seconds == 30
    assert s.confirmation_seconds == 600
    assert s.model_path == "custom/model.onnx"
    assert s.model_metadata_path == "custom/model.json"
    assert s.model_confidence_threshold == pytest.approx(0.82)
    assert s.log_file == "logs/trucktime.log"
    assert s.log_retention_days == 30
    assert s.dashboard_host == "0.0.0.0"
    assert s.dashboard_port == 8080
    assert s.dashboard_poll_seconds == 5
    assert s.config_table_name == "TruckTimeCfg"


@pytest.mark.parametrize(
    ("env_var", "value"),
    [
        ("SCAN_INTERVAL_SECONDS", "0"),
        ("CONFIRMATION_SECONDS", "-5"),
        ("FRAMES_PER_SCAN", "0"),
        ("FRAME_CAPTURE_INTERVAL_MS", "0"),
        ("MODEL_CONFIDENCE_THRESHOLD", "-0.1"),
        ("MODEL_CONFIDENCE_THRESHOLD", "1.1"),
        ("RTSP_RETRY_DELAY_SECONDS", "0"),
        ("RTSP_MAX_RETRY_DELAY_SECONDS", "2"),
        ("LOG_RETENTION_DAYS", "0"),
        ("DASHBOARD_PORT", "0"),
        ("DASHBOARD_PORT", "70000"),
        ("DASHBOARD_POLL_SECONDS", "0"),
    ],
)
def test_settings_validation_rejects_invalid_bounds(monkeypatch, env_var, value):
    monkeypatch.setenv("RTSP_URL", "rtsp://cam/stream")
    monkeypatch.setenv("SQL_CONNECTION_STR", "Driver=ODBC;Server=localhost;")
    monkeypatch.setenv(env_var, value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
