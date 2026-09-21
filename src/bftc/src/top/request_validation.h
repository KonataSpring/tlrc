#pragma once
#include "bftc/bftc.h"
namespace bftc::top {
void validate_split_merge_options(const SplitMergeOptions& opts);
void validate_scheduler_options(const SchedulerOptions& opts);
void validate_compress_tensor_views_request(const CompressTensorViewsRequest& req);
void validate_decompress_into_tensor_views_request(const DecompressIntoTensorViewsRequest& req);
}
