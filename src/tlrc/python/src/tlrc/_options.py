"""Python boundary parsing; native domains remain authoritative for membership."""
from __future__ import annotations

from typing import Any

from . import _C


def enum_value(enum_type: Any, value: object, *, field: str | None = None) -> Any:
    if isinstance(value, enum_type):
        if value in enum_type.__members__.values():
            return value
    elif isinstance(value, str):
        name = value.strip().replace("-", "_").replace(" ", "_").upper()
        member = enum_type.__members__.get(name)
        if member is not None:
            return member
    label = enum_type.__name__ if field is None else f"{field} ({enum_type.__name__})"
    raise ValueError(f"Unknown {label} value: {value!r}")


_OUTPUT_LOCATIONS = {
    "cpu": "cpu", "host": "cpu",
    "cuda": "cuda", "device": "cuda", "gpu": "cuda",
}
_LOAD_TARGETS = {
    **dict.fromkeys(("device_staged", "device", "cuda", "gpu"), _C.PackageLoadTarget.DEVICE_STAGED),
    **dict.fromkeys(("host_mmap", "mmap", "host", "cpu"), _C.PackageLoadTarget.HOST_MMAP),
}
_STAGING_MEMORY = {
    **dict.fromkeys(("pinned", "pin", "cuda_host", "page_locked"), _C.PackageLoadStagingMemory.PINNED),
    **dict.fromkeys(("pageable", "malloc", "host", "cpu"), _C.PackageLoadStagingMemory.PAGEABLE),
}


def _alias(value: object, aliases: dict[str, Any], field: str) -> Any:
    if isinstance(value, str):
        key = value.strip().lower().replace("-", "_")
        if key in aliases:
            return aliases[key]
    raise ValueError(f"{field} must be one of: {', '.join(aliases)}")


def normalize_output_location(value: str) -> str:
    return _alias(value, _OUTPUT_LOCATIONS, "output_location")


def normalize_package_load_target(value: object) -> Any:
    if isinstance(value, _C.PackageLoadTarget):
        return enum_value(_C.PackageLoadTarget, value)
    return _alias(value, _LOAD_TARGETS, "target")


def normalize_package_load_staging_memory(value: object) -> Any:
    if isinstance(value, _C.PackageLoadStagingMemory):
        return enum_value(_C.PackageLoadStagingMemory, value)
    return _alias(value, _STAGING_MEMORY, "staging_memory")
