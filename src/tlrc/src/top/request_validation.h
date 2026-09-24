#pragma once
#include "tlrc/tlrc.h"
namespace tlrc::top {
void validate_split_merge_options(const SplitMergeOptions& opts);
void validate_scheduler_options(const SchedulerOptions& opts);
void validate_compress_tensor_views_request(const EncodeRequest& req);
void validate_decompress_into_tensor_views_request(const DecodeRequest& req);
}
