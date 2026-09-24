import ctypes as _ctypes
import os as _os

import torch as _torch

try:
    import torch._C as _torch_C
except Exception:
    _torch_C = None
else:
    _global_mode = getattr(_ctypes, "RTLD_GLOBAL", getattr(_os, "RTLD_GLOBAL", None))
    if _global_mode is not None:
        _ctypes.CDLL(_torch_C.__file__, mode=_global_mode)

from . import _C

from .torch_api import (
    compression_package_container_declared_size,
    deserialize_compression_package_meta_binary,
    inspect_compression_package_container,
    load_compression_package_from_file,
    save_compression_package_to_file,
    serialize_compression_package_container_prefix,
    serialize_compression_package_meta_binary,
    tensors_decompress_merge,
    tensors_decompress_merge_segments,
    tensors_split_compress,
    tensors_split_compress_to_segments,
)
from .types import CompressionResult, DecompressionResult, SegmentedCompressionResult, TensorEntry

CodecAlgorithm = _C.CodecAlgorithm
CompressionMode = _C.CompressionMode
DataType = _C.DataType
ChecksumPolicy = _C.ChecksumPolicy
BitstreamKind = _C.BitstreamKind
ANSCompressionType = _C.ANSCompressionType
BitcompAlgorithm = _C.BitcompAlgorithm
DeflateAlgorithm = _C.DeflateAlgorithm
BatchedCodecBackend = _C.BatchedCodecBackend
VerifyStatus = _C.VerifyStatus
ExecutionMode = _C.ExecutionMode
PackageLoadTarget = _C.PackageLoadTarget
CodecExecutionKind = _C.CodecExecutionKind
TensorPrecision = _C.TensorPrecision
StoredPartKind = _C.StoredPartKind

CodecOptions = _C.CodecOptions
SchedulerOptions = _C.SchedulerOptions
PackageLoadOptions = _C.PackageLoadOptions
PackageLoadResult = _C.PackageLoadResult
PackageSaveOptions = _C.PackageSaveOptions
PackageSaveResult = _C.PackageSaveResult
PackageLoadStagingMemory = _C.PackageLoadStagingMemory
DecompressSelection = _C.DecompressSelection
CompressionPackage = _C.CompressionPackage
PayloadSegment = _C.PayloadSegment
PayloadDestinations = _C.PayloadDestinations
CompressionPackageMeta = _C.CompressionPackageMeta
CompressionPackageContainerInfo = _C.CompressionPackageContainerInfo
TensorPartDescriptor = _C.TensorPartDescriptor
TensorTaskMetrics = _C.TensorTaskMetrics
RunMetrics = _C.RunMetrics
BatchPlannerBatchReport = _C.BatchPlannerBatchReport
BatchPlannerReport = _C.BatchPlannerReport
LibraryRunReport = _C.LibraryRunReport
CodecRuntimeInfo = _C.CodecRuntimeInfo
TensorLayout = _C.TensorLayout
shutdown_workspace_pool = _C.shutdown_workspace_pool


__all__ = [
    "PayloadDestinations",
    "SegmentedCompressionResult",
    "tensors_split_compress_to_segments",
    "shutdown_workspace_pool",
    "ANSCompressionType",
    "BitcompAlgorithm",
    "DeflateAlgorithm",
    "BatchPlannerBatchReport",
    "BatchPlannerReport",
    "BatchedCodecBackend",
    "BitstreamKind",
    "ChecksumPolicy",
    "CodecAlgorithm",
    "CompressionMode",
    "CodecExecutionKind",
    "CodecOptions",
    "CodecRuntimeInfo",
    "CompressionPackage",
    "PayloadSegment",
    "tensors_decompress_merge_segments",
    "CompressionPackageContainerInfo",
    "CompressionPackageMeta",
    "CompressionResult",
    "compression_package_container_declared_size",
    "DataType",
    "DecompressSelection",
    "DecompressionResult",
    "ExecutionMode",
    "LibraryRunReport",
    "PackageLoadOptions",
    "PackageLoadResult",
    "PackageSaveOptions",
    "PackageSaveResult",
    "PackageLoadStagingMemory",
    "PackageLoadTarget",
    "RunMetrics",
    "SchedulerOptions",
    "serialize_compression_package_meta_binary",
    "serialize_compression_package_container_prefix",
    "save_compression_package_to_file",
    "StoredPartKind",
    "TensorEntry",
    "TensorLayout",
    "TensorPartDescriptor",
    "TensorPrecision",
    "TensorTaskMetrics",
    "VerifyStatus",
    "deserialize_compression_package_meta_binary",
    "inspect_compression_package_container",
    "load_compression_package_from_file",
    "tensors_decompress_merge",
    "tensors_split_compress",
]

del _ctypes
del _os
del _torch
del _torch_C
