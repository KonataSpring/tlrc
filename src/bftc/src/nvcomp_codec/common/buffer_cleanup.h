#pragma once
#include "bftc/nvcomp_codec.h"
namespace bftc::nvcomp_codec {
void free_compressed_buffer_safe(CompressedBuffer& buf);
}
