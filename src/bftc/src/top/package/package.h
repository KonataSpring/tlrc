#pragma once

#include "top/planner/payload_layout.h"
#include "top/planner/plan_types.h"

#include <cstddef>
#include <vector>

namespace bftc::top::package {
CompressionPackageMeta build_representation_meta(
    const CompressTensorViewsRequest&, const top::planner::InternalSplitCompressPlan&);
std::size_t finalize_representation_part(CompressionPackageMeta&, PackagePayloadKind);
}
