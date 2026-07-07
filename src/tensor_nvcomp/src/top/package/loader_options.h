#pragma once

#include "tensor_nvcomp.h"
#include "common/common_internal.h"

namespace tensor_nvcomp::top::package {

inline void validate_package_save_options(const PackageSaveOptions& opts) {
  if (opts.gpu < 0) {
    common::throw_invalid("PackageSaveOptions.gpu must be >= 0");
  }
  if (opts.staging_chunk_bytes == 0) {
    common::throw_invalid("PackageSaveOptions.staging_chunk_bytes must be > 0");
  }
  if (opts.use_default_stream != 0 && opts.use_default_stream != 1) {
    common::throw_invalid("PackageSaveOptions.use_default_stream must be 0 or 1");
  }
  if (opts.collect_io_metrics != 0 && opts.collect_io_metrics != 1) {
    common::throw_invalid("PackageSaveOptions.collect_io_metrics must be 0 or 1");
  }
}

inline void validate_package_load_options(const PackageLoadOptions& opts) {
  switch (opts.target) {
    case PackageLoadTarget::HOST_MMAP:
    case PackageLoadTarget::DEVICE_STAGED:
      break;
    default:
      common::throw_invalid("PackageLoadOptions.target has an unsupported value");
  }
  switch (opts.staging_memory) {
    case PackageLoadStagingMemory::PINNED:
    case PackageLoadStagingMemory::PAGEABLE:
      break;
    default:
      common::throw_invalid("PackageLoadOptions.staging_memory has an unsupported value");
  }
  if (opts.gpu < 0) {
    common::throw_invalid("PackageLoadOptions.gpu must be >= 0");
  }
  if (opts.use_default_stream != 0 && opts.use_default_stream != 1) {
    common::throw_invalid("PackageLoadOptions.use_default_stream must be 0 or 1");
  }
  if (opts.collect_io_metrics != 0 && opts.collect_io_metrics != 1) {
    common::throw_invalid("PackageLoadOptions.collect_io_metrics must be 0 or 1");
  }
}

inline void clear_package_save_metrics(PackageSaveResult& result) {
  result.total_wall_ms = 0.0;
  result.meta_write_ms = 0.0;
  result.payload_write_ms = 0.0;
  result.device_to_host_ms = 0.0;
  result.payload_chunk_count = 0;
}

inline void clear_package_load_metrics(PackageLoadResult& result) {
  result.total_wall_ms = 0.0;
  result.meta_read_ms = 0.0;
  result.payload_read_ms = 0.0;
  result.host_to_device_ms = 0.0;
  result.device_alloc_ms = 0.0;
  result.staging_alloc_ms = 0.0;
  result.staging_free_ms = 0.0;
  result.event_create_ms = 0.0;
  result.event_destroy_ms = 0.0;
  result.payload_open_ms = 0.0;
  result.exp_payload_read_ms = 0.0;
  result.sm_payload_read_ms = 0.0;
  result.exp_host_to_device_ms = 0.0;
  result.sm_host_to_device_ms = 0.0;
  result.effective_staging_chunk_bytes = 0;
  result.staging_slot_count = 0;
  result.payload_chunk_count = 0;
  result.exp_payload_chunk_count = 0;
  result.sm_payload_chunk_count = 0;
}

} // namespace tensor_nvcomp::top::package
