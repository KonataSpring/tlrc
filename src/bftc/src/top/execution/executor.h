#pragma once
#include "bftc/bftc.h"
namespace bftc::top::execution {
CompressTensorViewsResult compress_tensors(const CompressTensorViewsRequest&,
    const PayloadSegmentAllocator* destinations = nullptr);
DecompressIntoTensorViewsResult decompress_tensors(const DecompressIntoTensorViewsRequest&);
}  // namespace bftc::top::execution
