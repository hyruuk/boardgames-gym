"""What the player chose in the start menu, kept from one time to the next.

It is one JSON file in the place the system keeps an app's settings, in a ``boardgames-gym``
folder. A file that cannot be read is said so and left alone: the menu then starts from its
defaults.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


def settings_path() -> Path:
    """Where this computer keeps the player's choices."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "boardgames-gym" / "play.json"


def load(path: Path | None = None) -> dict[str, Any]:
    """The choices kept at ``path`` (the player's own file when None); none when there is no
    file, or when it cannot be read, which is said on the standard error."""
    path = settings_path() if path is None else path
    try:
        choices = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(choices, dict):
            raise ValueError("it does not hold a table of choices")
        return choices
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        print(f"boardgames-play: {path} is not read: {error}", file=sys.stderr)
        return {}


def save(choices: dict[str, Any], path: Path | None = None) -> None:
    """Keep ``choices`` at ``path`` (the player's own file when None). A file that cannot be
    written is said on the standard error, and playing goes on."""
    path = settings_path() if path is None else path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(choices, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as error:
        print(f"boardgames-play: {path} is not written: {error}", file=sys.stderr)
