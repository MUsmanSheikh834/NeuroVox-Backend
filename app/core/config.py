"""Core configuration and runtime environment helpers for NeuroVox Backend."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = BASE_DIR / "storage"
VOLUMES_DIR = STORAGE_DIR / "volumes"
COMPRESSED_DIR = STORAGE_DIR / "compressed"
CONFIGS_DIR = BASE_DIR / "configs"

DISCLAIMER_BANNER = "Research Prototype Only — Not for Clinical Diagnosis"
MOLECULAR_DISCLAIMER = "Research estimate — confirm via pathology."


class Settings(BaseSettings):
    app_name: str = "neurovox-backend"
    version: str = "0.1.0"
    default_seed: int = 42
    volume_grid: tuple[int, int, int] = (48, 48, 32)
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    model_config = SettingsConfigDict(env_prefix="NEUROVOX_", extra="ignore")


settings = Settings()

for directory in (STORAGE_DIR, VOLUMES_DIR, COMPRESSED_DIR):
    directory.mkdir(parents=True, exist_ok=True)
