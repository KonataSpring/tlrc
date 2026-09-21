#pragma once
#include "bftc/nvcomp_codec.h"
namespace bftc::nvcomp_codec {
std::size_t codec_io_alignment(const CodecOptions& opts, bool compress);
}
