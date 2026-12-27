"""Makes the demo unable to reach anything real, whatever the rest of the code does.

Python tells an audit hook about every file it opens, every database and every connection, before
it happens. This hook refuses all that the demo must never touch, and it cannot be switched off
again in the same program.

A folder named ``private`` is where the real log and notes live, so any path through one is refused.
macOS keeps its own system folders under ``/private``: ``/tmp`` is really ``/private/tmp``. Only that
leading part is ignored there, so a real ``private`` folder further down stays shut.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

LOCAL = ("127.0.0.1", "::1", "localhost", "", None)
PATH_EVENTS = {"open", "sqlite3.connect", "os.listdir", "os.scandir", "os.remove", "os.rename"}
SECRETS = {".env", "credentials.env"}
MAC = sys.platform == "darwin"
MAC_SYSTEM = {"etc", "tmp", "var"}


class DemoRefused(PermissionError):
    """The demo tried to leave its own temporary folder or this computer."""


def _path(value: Any) -> Path | None:
    if isinstance(value, bytes):
        value = os.fsdecode(value)
    if not isinstance(value, str | os.PathLike) or str(value) == ":memory:":
        return None
    text = str(value).removeprefix("file:").split("?")[0]
    return Path(os.path.abspath(text))


def _short(path: Path) -> Path:
    """On macOS the usual short form of a system folder: ``/tmp/x`` for ``/private/tmp/x``."""
    parts = path.parts
    if MAC and len(parts) > 2 and parts[1] == "private" and parts[2] in MAC_SYSTEM:
        return Path(parts[0], *parts[2:])
    return path


def refused(event: str, args: tuple, home: Path) -> str | None:
    """Why this must not happen in a demo that lives in ``home``; None when it may."""
    if event in PATH_EVENTS:
        home = _short(home)
        for value in args[:2] if event == "os.rename" else args[:1]:
            path = _path(value)
            if path is None or (path := _short(path)).is_relative_to(home):
                continue
            if path.name.lower() in SECRETS:
                return "the demo does not read keys"
            if "private" in (part.lower() for part in path.parts):
                return "the demo does not touch the private folder"
    elif event in ("socket.connect", "socket.sendto"):
        address = args[1]
        if isinstance(address, tuple) and address and address[0] not in LOCAL:
            return "the demo makes no network calls"
    elif event == "socket.getaddrinfo":
        host = args[0].decode() if isinstance(args[0], bytes) else args[0]
        if host not in LOCAL:
            return "the demo makes no network calls"
    elif event == "import" and str(args[0]).split(".")[0] == "keyring":
        return "the demo does not use the saved login"
    return None


def lock_down(home: Path) -> None:
    """From now on this program can only use ``home`` and this computer."""
    home = Path(os.path.abspath(home))

    def hook(event: str, args: tuple) -> None:
        if why := refused(event, args, home):
            raise DemoRefused(why)

    sys.addaudithook(hook)
