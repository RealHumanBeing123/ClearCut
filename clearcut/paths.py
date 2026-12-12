"""Where ClearCut keeps its downloaded models."""
import os
import sys
from pathlib import Path


def app_home() -> Path:
    """Set CLEARCUT_HOME to move it."""
    env = os.environ.get("CLEARCUT_HOME")
    if env:
        p = Path(env)
    elif sys.platform.startswith("win"):
        p = Path(os.environ.get("APPDATA", str(Path.home()))) / "ClearCut"
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Application Support" / "ClearCut"
    else:
        p = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "ClearCut"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    d = app_home() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d
