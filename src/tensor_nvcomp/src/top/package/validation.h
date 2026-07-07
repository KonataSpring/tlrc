#pragma once

#include "top/planner/plan_types.h"

namespace tensor_nvcomp::top::package {

void validate_tensor_layout(const TensorInfo& info);
void validate_codec_options(const CodecOptions& opts);
void validate_decompress_selection(const DecompressSelection& sel);
top::planner::SelectionMatchSummary collect_selected_descriptors(
    const CompressionPackageMeta& meta,
    const DecompressSelection& sel);
void validate_split_merge_options(const SplitMergeOptions& opts);
void validate_scheduler_options(const SchedulerOptions& opts);
void validate_compress_tensor_views_request(const CompressTensorViewsRequest& req);
void validate_compression_package_meta(const CompressionPackageMeta& meta);
void validate_decompress_into_tensor_views_request(
    const DecompressIntoTensorViewsRequest& req);

} // namespace tensor_nvcomp::top::package
