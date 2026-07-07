#pragma once

#include "top/execution/execution_internal.h"
#include "top/tensor_view_ops.h"

#include <memory>
#include <vector>

namespace tensor_nvcomp {

namespace top {

struct PreparedDecompressPlanHandle {
  std::shared_ptr<const top::planner::PreparedDecompressPlanTemplate> plan;
  double selection_ms = 0.0;
};

std::size_t total_storage_bytes(const std::vector<TensorInputView>& tensors);

LibraryRunReport make_empty_split_report(
    const ReportOptions& report_opts,
    const top::planner::InternalSplitCompressPlan& plan);

LibraryRunReport make_empty_decompress_report(
    const ReportOptions& report_opts,
    const top::planner::InternalDecompressMergePlan& plan);

PreparedDecompressPlanHandle get_prepared_decompress_plan(
    const CompressionPackageMeta& meta,
    const DecompressSelection& selection,
    bool collect_metrics = false);

top::planner::InternalDecompressMergePlan make_decompress_into_plan(
    const DecompressIntoTensorViewsRequest& req,
    bool collect_metrics = false);

namespace execution {

CompressTensorViewsResult execute_compress_tensor_views_serial(
    const CompressTensorViewsRequest& req);
CompressTensorViewsResult execute_compress_tensor_views_single_stream(
    const CompressTensorViewsRequest& req);
CompressTensorViewsResult execute_compress_tensor_views_multi_stream(
    const CompressTensorViewsRequest& req);

DecompressIntoTensorViewsResult execute_decompress_into_tensor_views_serial(
    const DecompressIntoTensorViewsRequest& req);
DecompressIntoTensorViewsResult execute_decompress_into_tensor_views_single_stream(
    const DecompressIntoTensorViewsRequest& req);
DecompressIntoTensorViewsResult execute_decompress_into_tensor_views_multi_stream(
    const DecompressIntoTensorViewsRequest& req);

} // namespace execution

CompressTensorViewsResult compress_tensor_views_device_only(
    const CompressTensorViewsRequest& req);
DecompressIntoTensorViewsResult decompress_into_tensor_views_device_only(
    const DecompressIntoTensorViewsRequest& req);

} // namespace top

using top::PreparedDecompressPlanHandle;
using top::get_prepared_decompress_plan;
using top::make_decompress_into_plan;
using top::make_empty_decompress_report;
using top::make_empty_split_report;
using top::total_storage_bytes;

CompressTensorViewsResult compress_tensor_views_device_only(
    const CompressTensorViewsRequest& req);
DecompressIntoTensorViewsResult decompress_into_tensor_views_device_only(
    const DecompressIntoTensorViewsRequest& req);

} // namespace tensor_nvcomp

