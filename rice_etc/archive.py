"""Local archive of downloaded forecast messages.

The models also read the six previous issues for each forecast date, which weather.com.cn does not keep online.
Every download is therefore saved as <home>/messages/<weather code>/<issue date>.json, and later forecasts for the
same place reuse the saved issues. Run `rice-etc update <places>` once a day (e.g. from cron) to keep the archive
complete; the home folder is ~/.rice_etc unless the environment variable RICE_ETC_HOME is set.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, timedelta
from pathlib import Path

from .features import Message


def home() -> Path:
    return Path(os.environ.get("RICE_ETC_HOME", Path.home() / ".rice_etc"))


def _path(code: str, issue: date) -> Path:
    if not re.fullmatch(r"\d{9}", str(code)):
        raise ValueError(f"not a weather.com.cn location code: {code!r}")
    return home() / "messages" / str(code) / f"{issue.isoformat()}.json"


def save(code: str, issue: date, msg: Message) -> Path:
    p = _path(code, issue)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(date=issue.isoformat(), weather=msg.weather, high=msg.high, low=msg.low, wind=msg.wind),
                              ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)   # atomic: a crash never leaves a half-written message
    return p


def load(code: str, issue: date) -> Message | None:
    p = _path(code, issue)
    if not p.exists():
        return None
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("date") != issue.isoformat():
            return None
        parts = [m[k] for k in ("weather", "high", "low", "wind")]
        if not all(isinstance(d, dict) and all(str(i) in d for i in range(1, 8)) for d in parts):
            return None
        return Message(*(dict(d) for d in parts))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None   # unreadable or inconsistent file: treated as a missing issue


def window(code: str, issue: date, n_prev: int = 6) -> dict[date, Message]:
    """Saved messages of the issue date and the n_prev previous days."""
    out = {}
    for j in range(n_prev + 1):
        d = issue - timedelta(days=j)
        m = load(code, d)
        if m is not None:
            out[d] = m
    return out
