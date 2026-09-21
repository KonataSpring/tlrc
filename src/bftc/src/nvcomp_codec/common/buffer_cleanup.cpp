#include "nvcomp_codec/common/buffer_cleanup.h"
namespace bftc::nvcomp_codec {
void free_compressed_buffer_safe(CompressedBuffer& buf) {
  if (buf.d_buffer.ptr != nullptr) {
    free_compressed_buffer(buf);
  }
  buf = CompressedBuffer{};
}

}
