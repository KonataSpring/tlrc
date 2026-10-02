"""Atomic publication for immutable paired benchmark references."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
from typing import Callable


def publish_json_once(
    path: Path, value: dict, compare_existing: Callable[[dict], None],
) -> None:
    """Publish readable UTF-8 JSON once, or validate the winning writer's value."""
    try:
        existing = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        pass
    else:
        compare_existing(json.loads(existing))
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        candidate = path.with_name(f".{path.name}.{secrets.token_hex(16)}.tmp")
        # Use ordinary result-file permissions, restricted by the process umask.
        # The exclusive name is never replaced, even if another writer owns it.
        fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        temporary = candidate
        try:
            handle = os.fdopen(fd, mode="w", encoding="utf-8", newline="\n")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            compare_existing(json.loads(path.read_text(encoding="utf-8")))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
