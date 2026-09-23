#include "nvcomp_codec/common/diagnostics.h"
#include "nvcomp_codec/common/batched_error.h"

namespace bftc::nvcomp_codec {
void populate_runtime_properties(CodecRuntimeInfo& info) {
  // The loaded library is process-stable. Query once, without CUDA work or waits.
  static const auto properties = [] {
    nvcompProperties_t value{};
    check_nvcomp(nvcompGetProperties(&value), "query loaded nvCOMP properties");
    return value;
  }();
  info.nvcomp_version = properties.version;
  info.nvcomp_cudart_version = properties.cudart_version;
}
}  // namespace bftc::nvcomp_codec
