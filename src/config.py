"""Application configuration loaded from environment variables and `.env`."""

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for src."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    rtsp_url: str = Field(min_length=1)
    sql_connection_str: str = Field(min_length=1)

    dispatch_table_name: str = Field(default="despachos_camiones", min_length=1)
    known_plates_table_name: str = Field(default="patentes_conocidas", min_length=1)

    scan_interval_seconds: int = Field(default=60, gt=0)
    confirmation_seconds: int = Field(default=900, gt=0)
    frames_per_scan: int = Field(default=3, gt=0)
    frame_capture_interval_ms: int = Field(default=300, gt=0)

    ocr_high_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    ocr_medium_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    max_fuzzy_distance: int = Field(default=1, ge=0)
    detector_model: str = Field(
        default="yolo-v9-s-608-license-plate-end2end",
        min_length=1,
    )

    rtsp_retry_delay_seconds: int = Field(default=5, gt=0)
    rtsp_max_retry_delay_seconds: int = Field(default=60, gt=0)

    log_level: str = Field(default="INFO", min_length=1)
    debug_images_dir: str = Field(default="out", min_length=1)

    @model_validator(mode="after")
    def _validate_cross_field_bounds(self) -> "Settings":
        if not (0.0 <= self.ocr_medium_confidence < self.ocr_high_confidence <= 1.0):
            raise ValueError("Expected 0.0 <= ocr_medium_confidence < ocr_high_confidence <= 1.0")
        if self.rtsp_max_retry_delay_seconds < self.rtsp_retry_delay_seconds:
            raise ValueError("rtsp_max_retry_delay_seconds must be >= rtsp_retry_delay_seconds")
        return self
