#include "bftc/bftc.h"
#include "common/cuda_utils.h"
#include "common/memory.h"
#include "nvcomp_codec/low_level/control_buffers.h"
#include <chrono>
#include "top/execution/executor.h"
#include "top/execution/pinned_windows.h"
#include "top/request_validation.h"

namespace bftc {

void shutdown_workspace_pool() {
  top::execution::shutdown_pinned_input_windows();
  nvcomp_codec::low_level::shutdown_control_buffer_pool();
  common::shutdown_workspace_reuse_pool();
}

CompressTensorViewsResult tensors_split_compress(const CompressTensorViewsRequest& req) {
  const bool metrics = common::metrics_enabled(req.report_opts);
  const auto begin = metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  top::validate_compress_tensor_views_request(req);
  const auto validation_ms = metrics ? common::wall_elapsed_ms(begin, std::chrono::steady_clock::now()) : 0.0;
  common::ScopedDevice device(req.split_merge_opts.gpu);
  // Execution owns the final HOST/DEVICE destination and all asynchronous
  // sources through one terminal wait. No intermediate public GPU package.
  auto result = top::execution::compress_tensors(req);
  if (result.report) {
    result.report->summary.validation_ms += validation_ms;
    result.report->summary.total_ms += validation_ms;
  }
  return result;
}

CompressToSegmentsResult tensors_split_compress_to_segments(
    const CompressTensorViewsRequest& req, const PayloadSegmentAllocator& allocator) {
  if (!allocator || req.package_buffer_allocator || req.output_location != MemoryLocation::HOST ||
      req.compression_mode == CompressionMode::NONE)
    common::throw_invalid("segmented compression requires an allocator, HOST output and an encoded mode");
  const bool metrics = common::metrics_enabled(req.report_opts);
  const auto begin = metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  top::validate_compress_tensor_views_request(req);
  const auto validation_ms = metrics ? common::wall_elapsed_ms(begin, std::chrono::steady_clock::now()) : 0.0;
  common::ScopedDevice device(req.split_merge_opts.gpu);
  auto result = top::execution::compress_tensors(req, &allocator);
  if (result.report) {
    result.report->summary.validation_ms += validation_ms;
    result.report->summary.total_ms += validation_ms;
  }
  return {std::move(result.package.meta), std::move(result.report)};
}

DecompressIntoTensorViewsResult tensors_decompress_merge(const DecompressIntoTensorViewsRequest& req) {
  const bool metrics = common::metrics_enabled(req.report_opts);
  const auto begin = metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  top::validate_decompress_into_tensor_views_request(req);
  const auto validation_ms = metrics ? common::wall_elapsed_ms(begin, std::chrono::steady_clock::now()) : 0.0;
  common::ScopedDevice device(req.split_merge_opts.gpu);
  // HOST output staging is admitted and retired per batch inside execution.
  auto result = top::execution::decompress_tensors(req);
  if (result.report) {
    result.report->summary.validation_ms += validation_ms;
    result.report->summary.total_ms += validation_ms;
  }
  return result;
}

} // namespace bftc
