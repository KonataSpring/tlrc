#pragma once
#include "bftc/bftc.h"

namespace bftc::top::execution {
CompressTensorViewsResult compress_representation(const CompressTensorViewsRequest& req);
DecompressIntoTensorViewsResult decompress_representation(
    const DecompressIntoTensorViewsRequest& req);
}  // namespace bftc::top::execution
