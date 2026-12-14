"""Environment-based runtime configuration for the CS2 Intelligence Lab backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _find_project_root() -> Path:
    """Resolve the ML repository root containing ``models/`` and ``reports/``."""
    env_root = os.getenv("CS2_LAB_PROJECT_ROOT")
    if env_root:
        candidate = Path(env_root).resolve()
        if (candidate / "models").is_dir() and (candidate / "reports").is_dir():
            return candidate
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "models").is_dir() and (candidate / "reports").is_dir():
            return candidate
    raise RuntimeError("Could not locate CS2 Cheat Detection repository root.")


def _load_dotenv_if_present(dotenv_path: Path) -> None:
    """Minimal .env loader (does not override already-set environment variables)."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _parse_origins(raw: str) -> tuple[str, ...]:
    items = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return tuple(dict.fromkeys(items))


@dataclass(frozen=True)
class Settings:
    """Immutable backend settings loaded from environment variables."""

    app_name: str
    app_version: str
    project_root: Path
    models_dir: Path
    metrics_dir: Path
    figures_dir: Path
    cors_origins: tuple[str, ...]
    cors_origin_regex: str | None
    max_upload_bytes: int
    host: str
    port: int


def get_settings() -> Settings:
    """Construct validated runtime settings."""
    project_root = _find_project_root()
    _load_dotenv_if_present(project_root / "backend" / ".env")

    default_origins = "http://localhost:5173,http://127.0.0.1:5173"
    cors_origins = _parse_origins(os.getenv("CS2_LAB_CORS_ORIGINS", default_origins))
    raw_regex = os.getenv("CS2_LAB_CORS_ORIGIN_REGEX", "").strip()
    cors_origin_regex = raw_regex or None

    raw_max_bytes = os.getenv("CS2_LAB_MAX_UPLOAD_BYTES", "5242880").strip()
    try:
        max_upload_bytes = max(65_536, int(raw_max_bytes))
    except ValueError:
        max_upload_bytes = 5_242_880

    raw_port = os.getenv("CS2_LAB_PORT", "8000").strip()
    try:
        port = int(raw_port)
    except ValueError:
        port = 8000

    return Settings(
        app_name="CS2 Intelligence Lab API",
        app_version="1.0.0",
        project_root=project_root,
        models_dir=project_root / "models",
        metrics_dir=project_root / "reports" / "metrics",
        figures_dir=project_root / "reports" / "figures",
        cors_origins=cors_origins,
        cors_origin_regex=cors_origin_regex,
        max_upload_bytes=max_upload_bytes,
        host=os.getenv("CS2_LAB_HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=port,
    )
