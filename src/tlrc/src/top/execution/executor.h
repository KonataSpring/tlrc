#pragma once
#include "tlrc/tlrc.h"
namespace tlrc::top::execution {
EncodeResult compress_tensors(const EncodeRequest&);
DecodeResult decompress_tensors(const DecodeRequest&);
}  // namespace tlrc::top::execution
