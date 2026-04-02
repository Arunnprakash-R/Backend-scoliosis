from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False)

    app_name: str = "Scoliosis Quantum-Hybrid Engine"
    app_version: str = "2.0.0"
    environment: Literal["development", "staging", "production", "test"] = "development"
    api_prefix: str = "/api"
    debug: bool = False

    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    trusted_hosts: list[str] = Field(default_factory=lambda: ["*"])

    max_upload_size_mb: int = 20
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60

    survey_session_ttl_minutes: int = 180
    report_output_dir: Path = Path("reports")
    temp_dir: Path = Path("temp")

    roboflow_api_key: str | None = None
    roboflow_object_model: str = "scoliosis-dgqy2/1"
    roboflow_classification_model: str = "scoliosis-myka6/1"
    roboflow_keypoint_model: str = "scoliosis-detection-7bemw/1"
    roboflow_api_url: str = "https://detect.roboflow.com"

    xray_model_entrypoint: str | None = "models.xray_inference"
    xray_model_dir: Path = Path("models")

    pdf_font_path: str | None = None
    pdf_language_fallback: str = "en"

    @field_validator("cors_origins", "trusted_hosts", mode="before")
    @classmethod
    def _parse_csv_or_list(cls, value: Any) -> list[str]:
        if value is None:
            return ["*"]
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            items = [item.strip() for item in value.split(",") if item.strip()]
            return items or ["*"]
        return ["*"]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
