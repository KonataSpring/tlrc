"""LMCache object boundary and grouped BFTC operation orchestration."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any, Sequence
import torch
import bftc as _bftc
from bftc.types import TensorEntry
from .options import _BftcBlobOptions, _make_options, _scheduler_with_external_stream
from .package import (
    BftcBlobParts, _split_package_to_group_parts, _blob_merge_signature,
    plan_blob_placements, merge_blob_metadata,
)
from .io import _write_blob_parts_to_flat_tensor, _parse_blob_views, _declared_blob_size, synchronize_external_stream
from .reports import _report_to_stats, _merge_report_stats

if TYPE_CHECKING:
    from lmcache.v1.memory_management import MemoryObj

class BftcBlobCodec:
    """Reusable compact-blob codec for LMCache BFTC mode."""

    def __init__(self, options: _BftcBlobOptions):
        self._options = options

    def compress_tensor_groups_to_parts_with_report(
        self,
        groups: Sequence[Sequence[torch.Tensor]],
        *,
        external_stream: int,
    ) -> tuple[list[BftcBlobParts], dict[str, int | float] | None]:
        """Compress many chunks in ONE codec call and split per-chunk blobs.

        Each inner sequence holds the GPU staging views of one chunk; the
        returned list maps 1:1 onto ``groups``. Every returned blob is fully
        self-contained.

        The EXP/SM payloads of the returned parts are zero-copy CUDA views
        into the shared PyTorch-owned batched package. ``write_blob_parts``
        enqueues async D2H copies for them; callers MUST call
        ``synchronize_external_stream`` after writing all blobs of a batch and
        BEFORE publishing any of them, and must keep the parts alive until
        that synchronization returns.
        """
        if not groups:
            return [], None
        entries: list[TensorEntry] = []
        group_sizes: list[int] = []
        next_index = 0
        for group_index, group in enumerate(groups):
            tensors = list(group)
            if not tensors:
                raise ValueError(
                    "bftc batched compression requires at least one "
                    f"tensor per chunk (chunk {group_index} is empty)"
                )
            group_sizes.append(len(tensors))
            for local_index, tensor in enumerate(tensors):
                entries.append(
                    TensorEntry(
                        name=f"lmcache.batch.{group_index}.{local_index}",
                        tensor=tensor,
                        layer_name=f"lmcache.batch.{group_index}",
                        tensor_index=next_index,
                    )
                )
                next_index += 1
        scheduler = _scheduler_with_external_stream(
            self._options.scheduler, external_stream
        )
        device = torch.device("cuda", self._options.gpu)
        ext_stream = torch.cuda.ExternalStream(int(external_stream), device=device)
        with torch.cuda.device(device), torch.cuda.stream(ext_stream):
            result = _bftc.tensors_split_compress(
                entries,
                codec=self._options.codec,
                scheduler=scheduler,
                output_location="cuda",
                generate_report=self._options.generate_report,
                compression_mode=self._options.compression_mode,
            )
            return (
                _split_package_to_group_parts(result.package, group_sizes),
                _report_to_stats(getattr(result, "report", None)),
            )

    def synchronize_external_stream(self, external_stream: int) -> None:
        """Block until all work enqueued on the external stream completed."""
        synchronize_external_stream(external_stream, self._options.gpu)

    def write_blob_parts(
        self,
        parts: BftcBlobParts,
        dst: MemoryObj,
        *,
        external_stream: int | None = None,
    ) -> int:
        dst_tensor = dst.tensor
        if dst_tensor is None:
            raise ValueError("bftc blob destination must be tensor-backed")
        return _write_blob_parts_to_flat_tensor(
            dst_tensor,
            parts,
            external_stream=external_stream,
            gpu=self._options.gpu,
        )

    def decompress_blobs_to_tensor_groups(
        self,
        srcs: Sequence[MemoryObj],
        groups: Sequence[Sequence[torch.Tensor]],
        *,
        external_stream: int,
    ) -> dict[str, int | float] | None:
        """Decompress many blobs into their GPU staging views in few calls.

        Blobs are merged into one device-resident package per codec-option
        signature, so the common case (one codec config) costs a single
        ``tensors_decompress_merge`` call for the whole batch. Outputs are
        valid when this returns (the merge call synchronizes internally).
        """
        if len(srcs) != len(groups):
            raise ValueError(
                "bftc batched decompression requires one tensor group "
                f"per blob: {len(srcs)} blobs vs {len(groups)} groups"
            )
        if not srcs:
            return None
        if external_stream <= 0:
            raise ValueError("external_stream must be a non-zero CUDA stream handle")
        specs: list[tuple[int, Any, torch.Tensor, torch.Tensor]] = []
        for blob_index, src in enumerate(srcs):
            src_tensor = src.tensor
            if src_tensor is None:
                raise ValueError("bftc blob source must be tensor-backed")
            meta, exp_view, sm_view = _parse_blob_views(src_tensor)
            if int(meta.tensor_count) != len(groups[blob_index]):
                raise ValueError(
                    "bftc blob tensor count must match GPU tensor "
                    f"view count: {int(meta.tensor_count)} vs "
                    f"{len(groups[blob_index])}"
                )
            specs.append((blob_index, meta, exp_view, sm_view))

        buckets: dict[tuple[str, ...], list[tuple[int, Any, torch.Tensor, torch.Tensor]]] = {}
        for spec in specs:
            buckets.setdefault(_blob_merge_signature(spec[1]), []).append(spec)
        report_stats: dict[str, int | float] | None = None
        for bucket in buckets.values():
            report_stats = _merge_report_stats(
                report_stats,
                self._decompress_blob_bucket(bucket, groups, external_stream),
            )
        return report_stats

    def _decompress_blob_bucket(
        self,
        bucket: list[tuple[int, Any, torch.Tensor, torch.Tensor]],
        groups: Sequence[Sequence[torch.Tensor]],
        external_stream: int,
    ) -> dict[str, int | float] | None:
        exp_total, sm_total, placements, source_total, base_alignment = plan_blob_placements(bucket)
        device = torch.device("cuda", self._options.gpu)
        ext_stream = torch.cuda.ExternalStream(int(external_stream), device=device)
        with torch.cuda.device(self._options.gpu), torch.cuda.stream(ext_stream):
            # torch's caching allocator is stream-ordered for the allocating
            # stream, so these staging buffers never trigger a device-wide
            # cudaMalloc/cudaFree synchronization.
            dev_exp = torch.empty(exp_total, dtype=torch.uint8, device=device)
            dev_sm = torch.empty(sm_total, dtype=torch.uint8, device=device)
            for (_, _, exp_view, sm_view), (exp_base, sm_base, _) in zip(
                bucket, placements, strict=True
            ):
                if exp_view.numel() > 0:
                    dev_exp[exp_base : exp_base + exp_view.numel()].copy_(
                        exp_view, non_blocking=True
                    )
                if sm_view.numel() > 0:
                    dev_sm[sm_base : sm_base + sm_view.numel()].copy_(
                        sm_view, non_blocking=True
                    )

        merged_meta, outputs = merge_blob_metadata(
            bucket, groups, placements, source_total, exp_total, sm_total, base_alignment
        )
        package = _bftc.CompressionPackage()
        package.exp_payload = dev_exp
        package.sm_payload = dev_sm
        package.meta = merged_meta
        scheduler = _scheduler_with_external_stream(
            self._options.scheduler, external_stream
        )
        with torch.cuda.device(device), torch.cuda.stream(ext_stream):
            result = _bftc.tensors_decompress_merge(
                package,
                outputs=outputs,
                scheduler=scheduler,
                generate_report=self._options.generate_report,
            )
        return _report_to_stats(getattr(result, "report", None))

    def declared_blob_size(self, src: MemoryObj) -> int:
        src_tensor = src.tensor
        if src_tensor is None:
            raise ValueError("bftc blob source must be tensor-backed")
        return _declared_blob_size(src_tensor)


def create_bftc_blob_codec(
    kwargs: dict[str, object] | None = None,
) -> BftcBlobCodec:
    return BftcBlobCodec(_make_options(dict(kwargs or {})))
