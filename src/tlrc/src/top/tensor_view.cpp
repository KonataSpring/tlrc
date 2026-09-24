#include "tlrc/tlrc.h"
#include "common/cuda_utils.h"
#include "common/memory.h"
#include "nvcomp_codec/low_level/control_buffers.h"
#include <chrono>
#include "top/execution/executor.h"
#include "top/execution/pinned_windows.h"
#include "top/request_validation.h"

namespace tlrc {

void shutdown_workspace_pool() {
  top::execution::shutdown_pinned_input_windows();
  nvcomp_codec::low_level::shutdown_control_buffer_pool();
  common::shutdown_workspace_reuse_pool();
}

EncodeResult encode(const EncodeRequest& req) {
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

DecodeResult decode(const DecodeRequest& req) {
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

} // namespace tlrc
