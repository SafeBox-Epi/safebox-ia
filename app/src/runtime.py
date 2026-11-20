"""Shared project paths and local caches for training and inference."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def runtime_settings() -> None:
    """Keep library settings and caches inside the project's local directory."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "local/ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/cache/matplotlib"))
    os.environ.setdefault("TORCH_HOME", str(ROOT / "local/cache/torch"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
