"""Zero-config local Lelu engine discovery (`~/.lelu/engine.json` + `engine.key`)."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .redact import redact_secrets

__all__ = ["LocalEngineInfo", "discover_local_engine"]


@dataclass(frozen=True)
class LocalEngineInfo:
    """Connection info for a locally running `lelu-mcp` engine."""

    base_url: str | None = None
    api_key: str | None = None

    def __repr__(self) -> str:
        key_repr = "'[REDACTED]'" if self.api_key else "None"
        return f"LocalEngineInfo(base_url={self.base_url!r}, api_key={key_repr})"


def _is_pid_alive(pid: int) -> bool:
    """Cross-platform process liveness check without sending a terminating signal."""
    if pid <= 0:
        return False
    if sys.platform.startswith("win"):
        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def discover_local_engine(lelu_home: Path | str | None = None) -> LocalEngineInfo:
    """Read `~/.lelu/engine.json` (or `$LELU_HOME`) and verify the engine PID is alive."""
    home = (
        Path(lelu_home)
        if lelu_home is not None
        else Path(os.environ.get("LELU_HOME") or (Path.home() / ".lelu"))
    )
    try:
        raw = json.loads((home / "engine.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return LocalEngineInfo()

    if not isinstance(raw, dict):
        return LocalEngineInfo()

    url = raw.get("url")
    pid = raw.get("pid")
    if (
        not isinstance(url, str)
        or not url.strip()
        or isinstance(pid, bool)
        or not isinstance(pid, int)
    ):
        return LocalEngineInfo()

    if not _is_pid_alive(pid):
        return LocalEngineInfo()

    api_key: str | None = None
    try:
        key_text = (home / "engine.key").read_text(encoding="utf-8").strip()
        api_key = key_text or None
    except OSError:
        api_key = None

    _ = redact_secrets  # keep module-level redaction contract explicit
    return LocalEngineInfo(base_url=url.strip().rstrip("/"), api_key=api_key)
