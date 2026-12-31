"""Files the agent may open: photos it saved itself, and paths the local user named.

The graph can be reached through an API, so a path found in its state is not proof that the person at
this computer chose it.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

_trusted: set[Path] = set()


@lru_cache(maxsize=1)
def _upload_dir() -> Path:
    """A new directory for this process that only the current user can read."""
    directory = Path(tempfile.mkdtemp(prefix="smart_fridge_")).resolve()
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    return directory


def save_upload(data: bytes, suffix: str) -> str:
    path = _upload_dir() / f"{uuid4().hex}{suffix}"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(data)
    return str(path)


def trust_local_path(path: str | Path) -> str:
    """Allow a path given on the command line. Never call this with a value from a request."""
    resolved = Path(path).expanduser().resolve()
    _trusted.add(resolved)
    return str(resolved)


def is_allowed(path: str) -> bool:
    resolved = Path(path).expanduser().resolve()
    return resolved in _trusted or resolved.parent == _upload_dir()


def discard_upload(path: str | None) -> None:
    """Delete a photo saved by `save_upload`. The user's own files are left alone."""
    if path and Path(path).resolve().parent == _upload_dir():
        Path(path).unlink(missing_ok=True)
