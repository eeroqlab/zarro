"""Run metadata conventions shared by the writers (core.py) and the reader (reader.py).

Keys in metadata.yaml and the group attributes:
- started, finished: ISO 8601 timestamps with a UTC offset (older runs: no offset)
- duration_s: seconds from started to finished
- status: one of STATUSES; missing while the run is going, or when its process died
- date: legacy, the time write_metadata()/close() ran
"""

import os
import tempfile
from datetime import datetime
from pathlib import Path

import yaml

STATUSES = ("completed", "stopped", "error", "interrupted")
SCANS = ("raster", "snake")


def now() -> datetime:
    """Current local time, timezone-aware."""
    return datetime.now().astimezone()


def check_status(status: str) -> str:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
    return status


def parse_time(value) -> datetime | None:
    """A datetime from ISO 8601 text (or one PyYAML already parsed); None if missing or unreadable."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def seconds_between(start, end) -> float | None:
    """end - start in seconds, or None when either is missing or one has a UTC offset and the other not."""
    start, end = parse_time(start), parse_time(end)
    if start is None or end is None or (start.tzinfo is None) != (end.tzinfo is None):
        return None
    return (end - start).total_seconds()


def read_yaml(path: Path) -> dict:
    """The file's mapping, or {} if it is missing or half-written."""
    try:
        data = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def update_yaml(path: Path, data: dict, *, defaults: dict | None = None, replace: bool = False) -> dict:
    """Merge *data* into the YAML file at *path* and return what was written.

    Keys in *defaults* are only set where the file has none. With replace=True the file's
    current content is dropped. The file is written to a temporary file next to it and moved
    into place, so a reader never sees it half-written.
    """
    path = Path(path)
    current = {} if replace else read_yaml(path)
    merged = {**(defaults or {}), **current, **data}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(yaml.safe_dump(merged, sort_keys=False))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return merged
