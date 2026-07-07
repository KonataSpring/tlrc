#pragma once

#include "top/planner/payload_layout.h"
#include "top/planner/plan_types.h"

#include <cstddef>
#include <vector>

namespace tensor_nvcomp::top::package {

CompressionPackageMeta build_package_meta_from_plan(
    const CodecOptions& codec_opts,
    const top::planner::InternalSplitCompressPlan& plan,
    std::size_t original_packed_storage_bytes,
    const top::planner::ExpPayloadLayout& exp_layout,
    const std::vector<std::size_t>& sm_payload_offsets,
    std::size_t exp_payload_bytes,
    std::size_t sm_payload_bytes);

} // namespace tensor_nvcomp::top::package
