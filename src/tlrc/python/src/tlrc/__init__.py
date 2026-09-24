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
    tlr_package_container_declared_size,
    deserialize_tlr_package_meta_binary,
    inspect_tlr_package_container,
    load_tlr_package_from_file,
    save_tlr_package_to_file,
    serialize_tlr_package_container_prefix,
    serialize_tlr_package_meta_binary,
    decode,
    encode,
)
from .types import EncodeResult, DecodeResult, TensorEntry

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
TlrPackage = _C.TlrPackage
PayloadSegment = _C.PayloadSegment
PayloadDestinations = _C.PayloadDestinations
TlrPackageMeta = _C.TlrPackageMeta
TlrPackageContainerInfo = _C.TlrPackageContainerInfo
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
    "TlrPackage",
    "PayloadSegment",
    "TlrPackageContainerInfo",
    "TlrPackageMeta",
    "EncodeResult",
    "tlr_package_container_declared_size",
    "DataType",
    "DecompressSelection",
    "DecodeResult",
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
    "serialize_tlr_package_meta_binary",
    "serialize_tlr_package_container_prefix",
    "save_tlr_package_to_file",
    "StoredPartKind",
    "TensorEntry",
    "TensorLayout",
    "TensorPartDescriptor",
    "TensorPrecision",
    "TensorTaskMetrics",
    "VerifyStatus",
    "deserialize_tlr_package_meta_binary",
    "inspect_tlr_package_container",
    "load_tlr_package_from_file",
    "decode",
    "encode",
]

del _ctypes
del _os
del _torch
del _torch_C
