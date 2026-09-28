#pragma once
#include "tlrc/tlrc.h"
#include "top/package/buffers.h"
#include <array>

namespace tlrc::top::package {
struct PayloadSpan {
  const std::uint8_t* ptr = nullptr;
  std::size_t bytes = 0;
  bool host = false;
  std::size_t registration_offset = 0;
  std::size_t registration_bytes = 0;
  const void* source_region = nullptr;
  std::size_t alignment = 1;
};
// Validates each backing view once, then resolves fields by checked offsets.
// Borrowed package/buffers must remain unchanged while this resolver is alive.
// Locations are local to this operation phase, never cached across requests.
class PayloadSourceResolver {
 public:
  PayloadSourceResolver(const TlrPackage&, int gpu);
  PayloadSpan resolve(const TensorPartDescriptor&, PackagePayloadKind) const;
 private:
  const TlrPackage& package_;
  std::array<std::vector<MemoryLocation>, 2> locations_;
};
void copy_to_payload_destinations(const TlrPackageMeta&, PayloadDestinations&,
    const std::vector<PayloadCopy>& exp, const std::vector<PayloadCopy>& sm,
    cudaStream_t stream, int gpu, PayloadTransferStats&);
}  // namespace tlrc::top::package
