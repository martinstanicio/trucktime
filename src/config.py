"""Application configuration loaded from environment variables and `.env`."""

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for src."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    rtsp_url: str = Field(min_length=1)
    sql_connection_str: str = Field(min_length=1)

    dispatch_table_name: str = Field(default="despachos_camiones", min_length=1)
    plates_table_name: str = Field(default="patentes", min_length=1)

    scan_interval_seconds: int = Field(default=60, gt=0)
    confirmation_seconds: int = Field(default=900, gt=0)
    frames_per_scan: int = Field(default=3, gt=0)
    frame_capture_interval_ms: int = Field(default=300, gt=0)

    model_path: str = Field(default="models/plate_classifier.onnx", min_length=1)
    model_metadata_path: str = Field(default="models/plate_classifier.json", min_length=1)
    model_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)

    rtsp_retry_delay_seconds: int = Field(default=5, gt=0)
    rtsp_max_retry_delay_seconds: int = Field(default=60, gt=0)

    log_level: str = Field(default="INFO", min_length=1)
    log_file: str | None = Field(default=None, min_length=1)
    log_retention_days: int = Field(default=14, ge=1)
    debug_images_dir: str = Field(default="out", min_length=1)

    dashboard_host: str = Field(default="127.0.0.1", min_length=1)
    dashboard_port: int = Field(default=11702, ge=1, le=65535)
    dashboard_poll_seconds: int = Field(default=10, gt=0)
    config_table_name: str = Field(default="TruckTime", min_length=1)

    @model_validator(mode="after")
    def _validate_cross_field_bounds(self) -> "Settings":
        if self.rtsp_max_retry_delay_seconds < self.rtsp_retry_delay_seconds:
            raise ValueError("rtsp_max_retry_delay_seconds must be >= rtsp_retry_delay_seconds")
        return self
