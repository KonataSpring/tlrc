"""LMCache object boundary and grouped TLRC operation orchestration."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any, Sequence
import torch
import time
import tlrc as _tlrc
from collections.abc import Callable
from .batching import GeometryCache, byte_batches
from .options import _TlrcBlobOptions, _make_options, _scheduler_with_external_stream
from .package import (
    TlrcBlobLayout, split_group_layouts, _blob_merge_signature,
    plan_blob_placements, merge_blob_metadata,
)
from .io import (
    prepare_blob_destination, _parse_blob_views, _declared_blob_size,
)
from .reports import _report_to_stats, _merge_report_stats

if TYPE_CHECKING:
    from lmcache.v1.memory_management import MemoryObj

class TlrcBlobCodec:
    """Reusable compact-blob codec for LMCache TLRC mode."""

    def __init__(self, options: _TlrcBlobOptions):
        self._options = options
        self._geometry = GeometryCache()

    @property
    def batch_bytes(self) -> int:
        """Validated byte target shared with host-owned GPU staging."""
        return self._options.batch_bytes

    def compress_tensor_groups_into(
        self, groups: Sequence[Sequence[torch.Tensor]],
        allocate: Callable[[int, TlrcBlobLayout], MemoryObj | None],
        *, external_stream: int,
    ) -> dict[str, int | float] | None:
        """Synchronously encode into host-allocated per-key blobs.

        allocate owns admission and may return None. No returned object may be
        published until this method succeeds. The host retains every allocation
        through errors; the core drains submitted writes before propagating them.
        """
        measured = self._options.generate_report
        scheduler = _scheduler_with_external_stream(self._options.scheduler, external_stream)
        device = torch.device("cuda", self._options.gpu)
        stream = torch.cuda.ExternalStream(external_stream, device=device)
        sizes = [sum(t.numel() * t.element_size() for t in group) for group in groups]
        combined = None
        for begin, end in byte_batches(sizes, self._options.batch_bytes):
            prepare_start = time.perf_counter() if measured else 0.0
            entries, group_sizes, hit = self._geometry.entries(groups[begin:end])
            prepare_ms = (time.perf_counter() - prepare_start) * 1000 if measured else 0.0
            callback_ms, prefix_bytes = 0.0, 0
            owners = []

            def destinations(meta):
                nonlocal callback_ms, prefix_bytes
                start = time.perf_counter() if measured else 0.0
                output = _tlrc.PayloadDestinations()
                exp, sm, discarded = [], [], []
                for index, layout in enumerate(split_group_layouts(meta, group_sizes)):
                    obj = allocate(begin + index, layout)
                    if obj is None:
                        discarded.extend(layout.tensor_indices)
                        continue
                    owners.append(obj)
                    if obj.tensor is None:
                        raise ValueError("tlrc destination must be tensor-backed")
                    fields = prepare_blob_destination(obj.tensor, layout, obj.host_transfer_spec())
                    if fields[0] is not None:
                        exp.append(fields[0])
                    if fields[1] is not None:
                        sm.append(fields[1])
                    prefix_bytes += len(layout.prefix)
                output.exp_segments = sorted(exp, key=lambda part: part.offset)
                output.sm_segments = sorted(sm, key=lambda part: part.offset)
                output.discarded_tensor_indices = discarded
                if measured:
                    callback_ms += (time.perf_counter() - start) * 1000
                return output

            start = time.perf_counter() if measured else 0.0
            with torch.cuda.device(device), torch.cuda.stream(stream):
                result = _tlrc.encode(
                    entries, destination_allocator=destinations, output_location="cpu", codec=self._options.codec, scheduler=scheduler,
                    compression_mode=self._options.compression_mode, generate_report=measured)
            stats = _report_to_stats(result.report)
            if stats is not None:
                stats.update(adapter_prepare_ms=prepare_ms, adapter_geometry_cache_hits=int(hit),
                             adapter_core_ms=(time.perf_counter() - start) * 1000,
                             adapter_metadata_ms=callback_ms, adapter_prefix_bytes=prefix_bytes,
                             adapter_device_payload_bytes=0, adapter_d2h_bytes=0, adapter_d2h_calls=0,
                             adapter_d2h_enqueue_ms=0.0, adapter_d2h_wait_ms=0.0)
            combined = _merge_report_stats(combined, stats)
        return combined

    def decompress_blobs_to_tensor_groups(
        self,
        srcs: Sequence[MemoryObj],
        groups: Sequence[Sequence[torch.Tensor]],
        *,
        external_stream: int,
    ) -> dict[str, int | float] | None:
        """Decompress many blobs into their GPU staging views in few calls.

        Metadata is rebased per codec signature; HOST payload segments remain
        borrowed from their MemoryObjs. The core admits and uploads complete
        tensor groups through bounded input slots. Outputs are ready on return.
        """
        if len(srcs) != len(groups):
            raise ValueError(
                "tlrc batched decompression requires one tensor group "
                f"per blob: {len(srcs)} blobs vs {len(groups)} groups"
            )
        if not srcs:
            return None
        if external_stream <= 0:
            raise ValueError("external_stream must be a non-zero CUDA stream handle")
        measured = self._options.generate_report
        prepare_start = time.perf_counter() if measured else 0.0
        specs: list[tuple[int, Any, torch.Tensor, torch.Tensor]] = []
        transfers: dict[int, tuple[int, int, int]] = {}
        for blob_index, src in enumerate(srcs):
            src_tensor = src.tensor
            if src_tensor is None:
                raise ValueError("tlrc blob source must be tensor-backed")
            meta, exp_view, sm_view = _parse_blob_views(src_tensor)
            if int(meta.tensor_count) != len(groups[blob_index]):
                raise ValueError(
                    "tlrc blob tensor count must match GPU tensor "
                    f"view count: {int(meta.tensor_count)} vs "
                    f"{len(groups[blob_index])}"
                )
            specs.append((blob_index, meta, exp_view, sm_view))
            host_offset, registration_bytes = src.host_transfer_spec()
            transfers[blob_index] = (src_tensor.data_ptr(), host_offset, registration_bytes)

        buckets: dict[tuple[str, ...], list[tuple[int, Any, torch.Tensor, torch.Tensor]]] = {}
        for spec in specs:
            buckets.setdefault(_blob_merge_signature(spec[1]), []).append(spec)
        prepare_ms = (time.perf_counter() - prepare_start) * 1000 if measured else 0.0
        report_stats: dict[str, int | float] | None = None
        for bucket in buckets.values():
            # Logical output volume, not metadata storage extent: an offset
            # staging view may describe a large prefix owned by other keys.
            sizes = [sum(t.numel() * t.element_size() for t in groups[index])
                     + int(exp.numel()) + int(sm.numel())
                     for index, _, exp, sm in bucket]
            for begin, end in byte_batches(sizes, self._options.batch_bytes):
                report_stats = _merge_report_stats(
                    report_stats,
                    self._decompress_blob_bucket(bucket[begin:end], groups, external_stream, transfers),
                )
        if report_stats is not None:
            report_stats["adapter_prepare_ms"] = prepare_ms
        return report_stats

    def _decompress_blob_bucket(
        self,
        bucket: list[tuple[int, Any, torch.Tensor, torch.Tensor]],
        groups: Sequence[Sequence[torch.Tensor]],
        external_stream: int,
        transfers: dict[int, tuple[int, int, int]],
    ) -> dict[str, int | float] | None:
        measured = self._options.generate_report
        metadata_start = time.perf_counter() if measured else 0.0
        exp_total, sm_total, placements, source_total, base_alignment = plan_blob_placements(bucket)
        merged_meta, outputs = merge_blob_metadata(
            bucket, groups, placements, source_total, exp_total, sm_total, base_alignment
        )
        exp_segments, sm_segments = [], []
        for (blob_index, _, exp_view, sm_view), (exp_base, sm_base, _) in zip(bucket, placements, strict=True):
            host_base, host_offset, registration_bytes = transfers[blob_index]
            for view, offset, segments in (
                (exp_view, exp_base, exp_segments), (sm_view, sm_base, sm_segments)
            ):
                if view.numel():
                    segments.append(_tlrc.PayloadSegment(
                        view, offset, host_offset + view.data_ptr() - host_base, registration_bytes
                    ))
        scheduler = _scheduler_with_external_stream(self._options.scheduler, external_stream)
        metadata_ms = (time.perf_counter() - metadata_start) * 1000 if measured else 0.0
        device = torch.device("cuda", self._options.gpu)
        ext_stream = torch.cuda.ExternalStream(int(external_stream), device=device)
        core_start = time.perf_counter() if measured else 0.0
        # No adapter GPU allocation/upload occurs before core validation. Sources
        # remain held by srcs/bucket and the host's read locks until this call ends.
        with torch.cuda.device(device), torch.cuda.stream(ext_stream):
            result = _tlrc.decode(
                _tlrc.TlrPackage(merged_meta, exp_segments=exp_segments, sm_segments=sm_segments),
                outputs=outputs,
                scheduler=scheduler, generate_report=measured,
            )
        core_ms = (time.perf_counter() - core_start) * 1000 if measured else 0.0
        stats = _report_to_stats(getattr(result, "report", None))
        if stats is not None:
            stats.update(adapter_metadata_ms=metadata_ms, adapter_core_ms=core_ms,
                         adapter_device_allocate_ms=0.0, adapter_device_payload_bytes=0,
                         adapter_h2d_enqueue_ms=0.0, adapter_h2d_gpu_ms=0.0,
                         adapter_h2d_bytes=0, adapter_h2d_calls=0)
        return stats

    def declared_blob_size(self, src: MemoryObj) -> int:
        src_tensor = src.tensor
        if src_tensor is None:
            raise ValueError("tlrc blob source must be tensor-backed")
        return _declared_blob_size(src_tensor)


def create_tlrc_blob_codec(
    kwargs: dict[str, object] | None = None,
) -> TlrcBlobCodec:
    return TlrcBlobCodec(_make_options(dict(kwargs or {})))
