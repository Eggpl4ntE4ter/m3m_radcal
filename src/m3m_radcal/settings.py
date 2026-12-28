"""Remember the GUI's last folders and the user's panel values between runs."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SETTINGS_PATH = Path.home() / ".m3m_radcal" / "settings.json"


def load_settings() -> dict[str, Any]:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(values: dict[str, Any]) -> None:
    """Merge values into the settings file; losing settings is never fatal."""
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        merged = {**load_settings(), **values}
        SETTINGS_PATH.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not save settings: %s", exc)
