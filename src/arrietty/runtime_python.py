from __future__ import annotations

import os
import shutil
import sys

from arrietty.config_base import ConfigError


def python_executable() -> str:
    """Resolve Python when a process wrapper has replaced argv[0]."""
    if sys.executable:
        return sys.executable
    try:
        active_binary = os.readlink("/proc/self/exe")
    except OSError:
        active_binary = ""
    if active_binary:
        return active_binary
    resolved = shutil.which("python") or shutil.which("python3")
    if resolved:
        return resolved
    raise ConfigError("Could not resolve the active Python interpreter.")
