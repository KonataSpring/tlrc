#pragma once
#include "bftc/bftc.h"
#include "top/package/buffers.h"

namespace bftc::top::package {
struct PayloadSpan {
  const std::uint8_t* ptr = nullptr;
  std::size_t bytes = 0;
  bool host = false;
  std::size_t registration_offset = 0;
  std::size_t registration_bytes = 0;
  const void* source_region = nullptr;
  std::size_t alignment = 1;
};
void validate_payload_source(const OwnedBuffer&, const std::vector<PayloadSegment>&,
                             std::size_t section_bytes, int gpu);
PayloadSpan resolve_payload_span(const DecompressIntoTensorViewsRequest&,
                                 const TensorPartDescriptor&, PackagePayloadKind);
void copy_to_payload_destinations(const CompressionPackageMeta&, PayloadDestinations&,
    const std::vector<PayloadCopy>& exp, const std::vector<PayloadCopy>& sm,
    cudaStream_t stream, int gpu, PayloadTransferStats&);
}  // namespace bftc::top::package
