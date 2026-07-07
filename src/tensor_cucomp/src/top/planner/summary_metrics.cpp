#include "common/common_internal.h"
#include "top/planner/payload_layout.h"
#include "top/planner/summary_metrics.h"

namespace tensor_cucomp::top::planner {

void populate_split_summary_metrics(
    LibraryRunReport& report,
    const ReportOptions& report_opts,
    const InternalSplitCompressPlan& plan,
    const CompressionPackage& pkg,
    double total_ms) {
  if (!common::metrics_enabled(report_opts)) {
    return;
  }

  auto& m = report.summary;
  m.total_ms = total_ms;
  m.plan_ms += plan.plan_ms;
  m.uncompressed_size_bytes = common::checked_add(sum_exp_logical_bytes(plan.tasks), sum_sm_logical_bytes(plan.tasks), "summary uncompressed bytes");
  m.compressed_size_bytes = common::checked_add(pkg.meta.exp_payload_bytes, pkg.meta.sm_payload_bytes, "summary compressed bytes");
  m.original_storage_bytes = pkg.meta.original_packed_storage_bytes;
  m.verify_status = VerifyStatus::NOT_RUN;

  if (m.compressed_size_bytes > 0) {
    m.compression_ratio =
        static_cast<double>(m.uncompressed_size_bytes) /
        static_cast<double>(m.compressed_size_bytes);
    m.compression_ratio_vs_original =
        static_cast<double>(m.original_storage_bytes) /
        static_cast<double>(m.compressed_size_bytes);
  }

  if (m.compress_ms > 0.0) {
    m.compression_throughput_gbs =
        (static_cast<double>(m.uncompressed_size_bytes) / 1e9) / (m.compress_ms / 1e3);
    m.compression_throughput_gbs_vs_original =
        (static_cast<double>(m.original_storage_bytes) / 1e9) / (m.compress_ms / 1e3);
  }
}

void populate_decompress_summary_metrics(
    LibraryRunReport& report,
    const ReportOptions& report_opts,
    const InternalDecompressMergePlan& plan,
    double total_ms) {
  if (!common::metrics_enabled(report_opts)) {
    return;
  }

  auto& m = report.summary;
  m.total_ms = total_ms;
  m.selection_ms += plan.selection_ms;
  m.plan_ms += plan.plan_ms;
  std::size_t exp_logical = 0;
  std::size_t sm_logical = 0;
  std::size_t exp_stored = 0;
  std::size_t sm_stored = 0;
  for (const auto& task : plan.tasks) {
    const auto& desc = *task.package_desc;
    exp_logical = common::checked_add(exp_logical, desc.exp_logical_bytes, "decompress summary exp logical bytes");
    sm_logical = common::checked_add(sm_logical, desc.sm_logical_bytes, "decompress summary sm logical bytes");
    exp_stored = common::checked_add(exp_stored, desc.exp_stored_bytes, "decompress summary exp stored bytes");
    sm_stored = common::checked_add(sm_stored, desc.sm_stored_bytes, "decompress summary sm stored bytes");
  }

  m.uncompressed_size_bytes = common::checked_add(exp_logical, sm_logical, "decompress summary uncompressed bytes");
  m.compressed_size_bytes = common::checked_add(exp_stored, sm_stored, "decompress summary compressed bytes");
  m.original_storage_bytes = 0;
  for (const auto& task : plan.tasks) {
    m.original_storage_bytes = common::checked_add(m.original_storage_bytes, task.info.storage_byte_size, "decompress summary original selected bytes");
  }
  m.verify_status = VerifyStatus::NOT_RUN;

  if (m.compressed_size_bytes > 0) {
    m.compression_ratio =
        static_cast<double>(m.uncompressed_size_bytes) /
        static_cast<double>(m.compressed_size_bytes);
    m.compression_ratio_vs_original =
        static_cast<double>(m.original_storage_bytes) /
        static_cast<double>(m.compressed_size_bytes);
  }

  if (m.decompress_ms > 0.0) {
    m.decompression_throughput_gbs =
        (static_cast<double>(m.uncompressed_size_bytes) / 1e9) / (m.decompress_ms / 1e3);
    m.decompression_throughput_gbs_vs_original =
        (static_cast<double>(m.original_storage_bytes) / 1e9) / (m.decompress_ms / 1e3);
  }
}

} // namespace tensor_cucomp::top::planner

