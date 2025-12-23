from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

_ENV_LOADED = False


def _parse_env_line(line: str) -> Optional[tuple[str, str]]:
    """Parse a single line from a .env file into a key/value pair.

    Empty lines and comments are ignored. Existing environment variables are not
    overwritten when later applied.
    """

    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None

    if "=" not in stripped:
        return None

    key, value = stripped.split("=", 1)
    key = key.replace("export ", "").strip()
    if not key:
        return None

    value = value.strip().strip('"').strip("'")
    return key, value


def load_env(dotenv_path: Optional[Path] = None) -> None:
    """Load environment variables from a .env file if present.

    This helper keeps the current process' environment intact: variables already
    set in ``os.environ`` are left unchanged. Subsequent calls are no-ops.
    """

    global _ENV_LOADED
    if _ENV_LOADED:
        return

    path = dotenv_path or (Path(__file__).resolve().parent.parent / ".env")
    if path.exists():
        for line in path.read_text().splitlines():
            parsed = _parse_env_line(line)
            if parsed is None:
                continue
            key, value = parsed
            os.environ.setdefault(key, value)
    _ENV_LOADED = True
