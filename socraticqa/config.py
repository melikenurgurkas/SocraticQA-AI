from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | os.PathLike | None = None) -> dict:
    p = Path(path or os.environ.get("SOCRATIC_CONFIG", ROOT / "configs" / "default.yaml"))
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_of(cfg: dict, key: str) -> Path:
    """Yapılandırmadaki yolu proje köküne göre çözer (models için ortam değişkeni önceliklidir)."""
    if key == "models" and os.environ.get("SOCRATIC_MODELS_DIR"):
        return Path(os.environ["SOCRATIC_MODELS_DIR"])
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p
