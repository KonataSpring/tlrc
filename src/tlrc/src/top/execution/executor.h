#pragma once
#include "tlrc/tlrc.h"
namespace tlrc::top { struct ValidatedDecodeRequest; }
namespace tlrc::top::execution {
EncodeResult compress_tensors(const EncodeRequest&);
DecodeResult decompress_tensors(const DecodeRequest&, const ValidatedDecodeRequest&);
}  // namespace tlrc::top::execution
