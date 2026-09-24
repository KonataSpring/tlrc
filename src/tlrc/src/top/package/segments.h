#pragma once
#include "tlrc/tlrc.h"
#include "top/package/buffers.h"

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
void validate_package_payload_sources(const TlrPackage&, int gpu);
PayloadSpan resolve_payload_span(const TlrPackage&,
                                 const TensorPartDescriptor&, PackagePayloadKind, int gpu);
void copy_to_payload_destinations(const TlrPackageMeta&, PayloadDestinations&,
    const std::vector<PayloadCopy>& exp, const std::vector<PayloadCopy>& sm,
    cudaStream_t stream, int gpu, PayloadTransferStats&);
}  // namespace tlrc::top::package
