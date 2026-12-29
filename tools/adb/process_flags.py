"""Shared subprocess flags for quiet Windows background services."""
from __future__ import annotations

import subprocess
import sys


NO_WINDOW = (
    getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if sys.platform == "win32"
    else 0
)
