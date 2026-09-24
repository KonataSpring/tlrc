#pragma once
#include "tlrc/tlrc.h"
namespace tlrc::top::execution {
EncodeResult compress_copy_only(const EncodeRequest&);
DecodeResult decompress_copy_only(const DecodeRequest&);
}  // namespace tlrc::top::execution
