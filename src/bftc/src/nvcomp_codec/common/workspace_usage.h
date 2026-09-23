#pragma once
#include <cstddef>
namespace bftc::nvcomp_codec {
// Allocation capacities, never logical field/view sizes. No top-level policy.
struct CodecWorkspaceUsage {
  std::size_t codec = 0;
  std::size_t aux = 0;
  std::size_t intermediate = 0;
  std::size_t pack_tensor = 0;
  std::size_t pack_subchunk = 0;
};
}  // namespace bftc::nvcomp_codec
