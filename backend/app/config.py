"""Central runtime configuration.

Every tunable knob for the backend lives here so deployment changes never
require touching business logic. Values can be overridden with environment
variables (or a `.env` file) using the `SOA_` prefix, e.g. `SOA_DEVICE=cuda`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SOA_",
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Service identity --------------------------------------------------
    app_name: str = "OrthoScan AI"
    app_version: str = "1.0.0"
    api_prefix: str = "/api"

    # --- Networking --------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # --- Storage -----------------------------------------------------------
    storage_dir: Path = BACKEND_ROOT / "storage"
    weights_dir: Path = BACKEND_ROOT / "weights"
    database_url: str = f"sqlite:///{(BACKEND_ROOT / 'storage' / 'orthoscan.db').as_posix()}"

    # --- Upload limits -----------------------------------------------------
    max_upload_bytes: int = 20 * 1024 * 1024  # 20 MB
    allowed_mime_types: str = "image/png,image/jpeg,image/jpg,image/bmp,image/tiff,image/webp"

    # --- Inference ---------------------------------------------------------
    device: str = "auto"  # auto | cpu | cuda
    image_size: int = 320
    warmup_on_startup: bool = True
    torch_threads: int = 0  # 0 -> let torch decide
    # Below this routing confidence the API asks the user to confirm the body region
    router_min_confidence: float = 0.55
    # Below this classification confidence the report is flagged "low confidence"
    low_confidence_threshold: float = 0.60

    # --- Explainability ----------------------------------------------------
    gradcam_enabled: bool = True
    gradcam_alpha: float = 0.42  # heatmap opacity when blended over the x-ray

    # --- Retention ---------------------------------------------------------
    keep_uploaded_images: bool = True

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def allowed_mime_list(self) -> list[str]:
        return [m.strip().lower() for m in self.allowed_mime_types.split(",") if m.strip()]

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def heatmaps_dir(self) -> Path:
        return self.storage_dir / "heatmaps"

    def ensure_dirs(self) -> None:
        for directory in (self.storage_dir, self.uploads_dir, self.heatmaps_dir, self.weights_dir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


settings = get_settings()
