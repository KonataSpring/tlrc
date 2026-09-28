#pragma once

#include "top/planner/payload_layout.h"
#include "top/planner/plan_types.h"

#include <cstddef>
#include <vector>

namespace tlrc::top::package {
// Copy package-wide fields without copying the descriptor/sidecar arrays.
TlrPackageMeta metadata_header(const TlrPackageMeta&);
TlrPackageMeta build_representation_meta(
    const EncodeRequest&, const top::planner::InternalSplitCompressPlan&);
std::size_t finalize_representation_part(TlrPackageMeta&, PackagePayloadKind);
}
