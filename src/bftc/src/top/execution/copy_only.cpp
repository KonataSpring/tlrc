#include "top/execution/copy_only.h"
#include "top/execution/memory_budget.h"
#include "common/host_memory.h"
#include "common/memory.h"
#include "top/package/segments.h"
#include <cstring>
#include "top/package/buffers.h"
#include "top/package/package.h"
#include "top/planner/codec_options.h"
#include "top/planner/decompress_plan.h"
#include "top/planner/execution_plan.h"
#include "top/planner/representation.h"
#include "top/planner/summary_metrics.h"

namespace bftc::top::execution {
namespace pl = bftc::top::planner;
namespace {
bool copy_raw_bytes(void* dst, const void* src, std::size_t bytes, cudaStream_t stream, int gpu) {
  if (bytes == 0) return false;
  const auto source = common::detect_memory_location(src, bytes, "raw source", gpu);
  const auto target = common::detect_memory_location(dst, bytes, "raw target", gpu);
  const bool device_work = source == MemoryLocation::DEVICE || target == MemoryLocation::DEVICE;
  // An explicitly aliased device view still needs producer-stream readiness.
  if (dst == src) return device_work;
  if (source == MemoryLocation::HOST && target == MemoryLocation::HOST) {
    std::memmove(dst, src, bytes);
  } else if (target == MemoryLocation::HOST) {
    common::copy_buffer_to_host_async(dst, src, bytes, stream, "raw device to host copy");
  } else if (source == MemoryLocation::HOST) {
    common::copy_buffer_to_device_async(dst, src, bytes, stream, "raw host to device copy");
  } else {
    common::copy_device_to_device_async(dst, src, bytes, stream, "raw device copy");
  }
  return device_work;
}
}  // namespace
CompressTensorViewsResult compress_copy_only(const CompressTensorViewsRequest& req) {
  const bool metrics = common::metrics_enabled(req.report_opts);
  const auto start = std::chrono::steady_clock::now();
  common::StreamHandle main(
      req.scheduler_opts.external_stream,
      pl::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  auto plan = pl::make_tensor_plan(req, metrics);
  CompressionPackageOwner owner;
  auto& pkg = owner.get();
  pkg.meta = package::build_representation_meta(req, plan);
  common::StreamExceptionSyncGuard guard(main.stream);
  bool device_work = false;
  const auto allocate = [&](PackagePayloadKind part, std::size_t bytes) {
    if (req.output_location == MemoryLocation::HOST && !req.package_buffer_allocator)
      return common::allocate_host_buffer(bytes, req.scheduler_opts.pinned_host_outputs != 0);
    return package::allocate_package_payload_buffer(req.package_buffer_allocator, part, bytes,
                                                    req.output_location, main.stream,
                                                    req.split_merge_opts.gpu, true);
  };
  if (req.output_location == MemoryLocation::DEVICE && !req.package_buffer_allocator) {
    MemoryBudget memory(req.split_merge_opts.gpu);
    const auto available = memory.reclaim(pkg.meta.exp_payload_bytes, memory.free_bytes());
    memory.require(pkg.meta.exp_payload_bytes, available, "NONE raw payload allocation");
  }
  if (req.output_location == MemoryLocation::HOST && !req.package_buffer_allocator)
    common::require_host_memory(pkg.meta.exp_payload_bytes, "NONE CPU output");
  pkg.exp_payload = allocate(PackagePayloadKind::EXP, pkg.meta.exp_payload_bytes);
  // The empty section is still an allocator/ownership boundary (not scratch).
  // In particular, the Python bridge retains both allocator-returned tensors.
  pkg.sm_payload = allocate(PackagePayloadKind::SM, 0);
  for (std::size_t i = 0; i < req.tensors.size(); ++i) {
    const auto& input = req.tensors[i];
    const auto& d = pkg.meta.tensors[i];
    device_work |= copy_raw_bytes(common::add_byte_offset(static_cast<std::uint8_t*>(pkg.exp_payload.ptr),
                                           d.exp_payload_offset),
                   common::add_byte_offset(static_cast<const std::uint8_t*>(input.ptr),
                                           pl::raw_part_offset(input.precision, input.layout)),
                   d.exp_logical_bytes, main.stream, req.split_merge_opts.gpu);
  }
  if (device_work)
    common::check_cuda(cudaStreamSynchronize(main.stream), "copy-only package completion");
  guard.dismiss();
  CompressTensorViewsResult result;
  if (metrics) {
    auto report = pl::make_empty_split_report(req.report_opts, plan);
    pl::populate_split_summary_metrics(
        report, req.report_opts, plan, pkg,
        common::wall_elapsed_ms(start, std::chrono::steady_clock::now()));
    pl::describe_representation_report(report, pkg.meta, req.scheduler_opts);
    result.report = std::move(report);
  }
  result.package = owner.release();
  return result;
}

DecompressIntoTensorViewsResult decompress_copy_only(const DecompressIntoTensorViewsRequest& req) {
  const bool metrics = common::metrics_enabled(req.report_opts);
  const auto start = std::chrono::steady_clock::now();
  common::StreamHandle main(
      req.scheduler_opts.external_stream,
      pl::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  auto plan = pl::make_decompress_into_plan(req, metrics);
  common::StreamExceptionSyncGuard guard(main.stream);
  bool device_work = false;
  CompressionPackageMeta selected = req.package.meta;
  selected.tensors.clear();
  for (const auto& task : plan.tasks) {
    const auto& d = *task.package_desc;
    selected.tensors.push_back(d);
    const auto span = package::resolve_payload_span(req, d, PackagePayloadKind::EXP);
    for (std::size_t offset = 0; offset < span.bytes;) {
      auto bytes = span.bytes - offset;
      if (span.host && span.registration_bytes)
        bytes = std::min(bytes, span.registration_bytes - (span.registration_offset + offset) % span.registration_bytes);
      device_work |= copy_raw_bytes(
          common::add_byte_offset(task.packed_output_base,
              pl::raw_part_offset(task.info.precision, task.info.layout) + offset),
          span.ptr + offset, bytes, main.stream, req.split_merge_opts.gpu);
      offset += bytes;
    }
  }
  selected.tensor_count = selected.tensors.size();
  if (device_work)
    common::check_cuda(cudaStreamSynchronize(main.stream), "copy-only restore completion");
  guard.dismiss();
  DecompressIntoTensorViewsResult result;
  if (metrics) {
    auto report = pl::make_empty_decompress_report(req.report_opts, plan);
    pl::populate_decompress_summary_metrics(
        report, req.report_opts, plan,
        common::wall_elapsed_ms(start, std::chrono::steady_clock::now()));
    pl::describe_representation_report(report, selected, req.scheduler_opts);
    result.report = std::move(report);
  }
  return result;
}
}  // namespace bftc::top::execution
