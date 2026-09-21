#pragma once
#include "bftc/bftc.h"
namespace bftc::top::execution {
CompressTensorViewsResult compress_copy_only(const CompressTensorViewsRequest&);
DecompressIntoTensorViewsResult decompress_copy_only(const DecompressIntoTensorViewsRequest&);
}  // namespace bftc::top::execution
