"""One LMCache object's GPU codec boundary; no cache policy or payload DMA."""
from collections.abc import Sequence
from typing import Any

import torch
import tlrc

from .options import parse_options
from .package import allocate_decode_buffer, assemble_device_blob, device_package, inspect_host_blob


class TlrcBlobCodec:
    def __init__(self, options: dict[str, object], *,
                 policy_optimizations: bool = False) -> None:
        if type(policy_optimizations) is not bool:
            raise ValueError("policy_optimizations must be a boolean")
        self._config = parse_options(options)
        self._policy_optimizations = policy_optimizations

    @staticmethod
    def _scheduler(external_stream: int) -> Any:
        if external_stream <= 0:
            raise ValueError("external_stream must be a non-zero CUDA stream")
        scheduler = tlrc.SchedulerOptions()
        scheduler.external_stream = external_stream
        scheduler.use_default_stream = 0
        return scheduler

    @staticmethod
    def inspect(blob: torch.Tensor) -> Any:
        return inspect_host_blob(blob)

    def allocate_decode_buffer(self, info: Any, device: torch.device) -> torch.Tensor:
        return allocate_decode_buffer(
            info, device, align_payload=self._policy_optimizations)

    def encode(self, tensors: Sequence[torch.Tensor], *,
               external_stream: int) -> torch.Tensor:
        if not tensors or not all(t.is_cuda for t in tensors):
            raise ValueError("LMCache encode requires a nonempty CUDA tensor group")
        device = tensors[0].device
        if any(t.device != device for t in tensors):
            raise ValueError("All tensors in one cache object must share a CUDA device")
        scheduler = self._scheduler(external_stream)
        stream = torch.cuda.ExternalStream(external_stream, device=device)
        result = blob = None
        with torch.cuda.device(device), torch.cuda.stream(stream):
            try:
                result = tlrc.encode(
                    {f"tensor{i}": tensor for i, tensor in enumerate(tensors)},
                    compression_mode=self._config.compression_mode,
                    codec=self._config.codec, scheduler=scheduler,
                    output_location="cuda")
                blob = assemble_device_blob(result.package)
            finally:
                # Core payload owners and prefix storage must survive all
                # assembly reads, including a partial assembly failure.
                stream.synchronize()
        return blob

    def decode(self, blob: torch.Tensor, info: Any,
               outputs: Sequence[torch.Tensor], *, external_stream: int) -> None:
        if len(outputs) != int(info.meta.tensor_count):
            raise ValueError("Stored tensor count differs from target KV layout")
        if not outputs or any(t.device != blob.device for t in outputs):
            raise ValueError("Decode outputs and compressed input must share a CUDA device")
        scheduler = self._scheduler(external_stream)
        stream = torch.cuda.ExternalStream(external_stream, device=blob.device)
        with torch.cuda.device(blob.device), torch.cuda.stream(stream):
            tlrc.decode(
                device_package(
                    blob, info, borrow_payloads=self._policy_optimizations),
                outputs={f"tensor{i}": tensor for i, tensor in enumerate(outputs)},
                scheduler=scheduler)


def create_tlrc_blob_codec(
    options: dict[str, object] | None = None, *,
    policy_optimizations: bool = False,
) -> TlrcBlobCodec:
    return TlrcBlobCodec(
        dict(options or {}), policy_optimizations=policy_optimizations)
