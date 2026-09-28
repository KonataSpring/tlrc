#pragma once
#include "tlrc/tlrc.h"
namespace tlrc::top { struct ValidatedDecodeRequest; }
namespace tlrc::top::execution {
EncodeResult compress_copy_only(const EncodeRequest&);
DecodeResult decompress_copy_only(const DecodeRequest&, const ValidatedDecodeRequest&);
}  // namespace tlrc::top::execution
