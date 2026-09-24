from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(slots=True)
class TensorEntry:
    name: str
    tensor: torch.Tensor
    layer_name: str = ""
    tensor_index: int | None = None


@dataclass(slots=True)
class CompressionResult:
    package: Any
    report: Any | None


@dataclass(slots=True)
class SegmentedCompressionResult:
    meta: Any
    report: Any | None


@dataclass(slots=True)
class DecompressionResult:
    entries: list[TensorEntry]
    report: Any | None

    def to_dict(self, *, strict_unique_names: bool = True) -> dict[str, torch.Tensor]:
        output: dict[str, torch.Tensor] = {}
        for entry in self.entries:
            if strict_unique_names and entry.name in output:
                raise ValueError(
                    f"DecompressionResult.to_dict encountered duplicate tensor name: {entry.name!r}"
                )
            output[entry.name] = entry.tensor
        return output
