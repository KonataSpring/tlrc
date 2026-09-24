#include "top/package/segments.h"
#include "common/memory.h"
#include <algorithm>
#include <unordered_set>

namespace bftc::top::package {
void validate_payload_source(const OwnedBuffer& flat, const std::vector<PayloadSegment>& segments,
                             std::size_t section_bytes, int gpu) {
  if (segments.empty()) {
    if (flat.bytes < section_bytes) common::throw_invalid("package payload is smaller than metadata section");
    common::detect_memory_location(flat.ptr, flat.bytes, "package payload", gpu);
    return;
  }
  if (flat.ptr || flat.bytes) common::throw_invalid("a section cannot use flat and segmented payloads together");
  std::size_t previous_end = 0;
  for (const auto& segment : segments) {
    if (segment.offset < previous_end) common::throw_invalid("payload segments must be ordered and nonoverlapping");
    common::validate_range_within(segment.offset, segment.buffer.bytes, section_bytes, "payload segment");
    common::checked_add(segment.host_registration_offset, segment.buffer.bytes, "host registration range");
    const auto location = common::detect_memory_location(segment.buffer.ptr, segment.buffer.bytes, "payload segment", gpu);
    if (location != MemoryLocation::HOST && segment.host_registration_bytes)
      common::throw_invalid("host registration boundaries require HOST payload");
    previous_end = segment.offset + segment.buffer.bytes;
  }
}

PayloadSpan resolve_payload_span(const DecompressIntoTensorViewsRequest& req,
                                 const TensorPartDescriptor& desc, PackagePayloadKind part) {
  const bool exp = part == PackagePayloadKind::EXP;
  const auto bytes = exp ? desc.exp_stored_bytes : desc.sm_stored_bytes;
  if (!bytes) return {};
  const auto offset = exp ? desc.exp_payload_offset : desc.sm_payload_offset;
  const auto& segments = exp ? req.exp_segments : req.sm_segments;
  const OwnedBuffer* buffer = exp ? &req.package.exp_payload : &req.package.sm_payload;
  std::size_t displacement = offset, registration_offset = 0, registration_bytes = 0;
  if (!segments.empty()) {
    auto found = std::upper_bound(segments.begin(), segments.end(), offset,
        [](std::size_t value, const PayloadSegment& segment) { return value < segment.offset; });
    if (found == segments.begin()) common::throw_invalid("stored field has no payload segment");
    --found;
    buffer = &found->buffer;
    displacement = offset - found->offset;
    registration_offset = common::checked_add(found->host_registration_offset, displacement, "host segment offset");
    registration_bytes = found->host_registration_bytes;
  }
  common::validate_range_within(displacement, bytes, buffer->bytes, "stored field must fit within one payload segment");
  const auto* ptr = static_cast<const std::uint8_t*>(buffer->ptr) + displacement;
  const bool host = common::detect_memory_location(ptr, bytes, "stored field", req.split_merge_opts.gpu) == MemoryLocation::HOST;
  return {ptr, bytes, host, registration_offset, registration_bytes,
          buffer->ptr, std::max<std::size_t>(1, req.package.meta.payload_alignment)};
}
void copy_to_payload_destinations(const CompressionPackageMeta& meta, PayloadDestinations& destinations,
    const std::vector<PayloadCopy>& exp, const std::vector<PayloadCopy>& sm,
    cudaStream_t stream, int gpu, PayloadTransferStats& stats) {
  std::unordered_set<std::size_t> discarded;
  for (auto index : destinations.discarded_tensor_indices) {
    if (!discarded.insert(index).second || std::none_of(meta.tensors.begin(), meta.tensors.end(),
        [&](const auto& descriptor) { return descriptor.tensor_index == index; }))
      common::throw_invalid("invalid or duplicate discarded tensor index");
  }
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> physical;
  std::vector<std::vector<PayloadCopy>> planned[2];
  for (int part = 0; part < 2; ++part) {
    auto& segments = part ? destinations.sm_segments : destinations.exp_segments;
    const auto bytes = part ? meta.sm_payload_bytes : meta.exp_payload_bytes;
    if (!segments.empty()) validate_payload_source({}, segments, bytes, gpu);
    planned[part].resize(segments.size());
    for (const auto& segment : segments) {
      if (common::detect_memory_location(segment.buffer.ptr, segment.buffer.bytes, "output segment", gpu)
          != MemoryLocation::HOST) common::throw_invalid("output segments must reside on HOST");
      const auto start = reinterpret_cast<std::uintptr_t>(segment.buffer.ptr);
      if (segment.buffer.bytes) physical.emplace_back(start,
          common::checked_add(start, segment.buffer.bytes, "output segment address"));
    }
    const auto& copies = part ? sm : exp;
    if (copies.size() != meta.tensors.size()) common::throw_runtime("incomplete output copy descriptions");
    for (std::size_t i = 0; i < copies.size(); ++i) {
      if (discarded.count(meta.tensors[i].tensor_index) || !copies[i].bytes) continue;
      auto found = std::upper_bound(segments.begin(), segments.end(), copies[i].offset,
          [](auto value, const auto& segment) { return value < segment.offset; });
      if (found == segments.begin()) common::throw_invalid("output field has no destination segment");
      --found;
      auto copy = copies[i];
      copy.offset -= found->offset;
      common::validate_range_within(copy.offset, copy.bytes, found->buffer.bytes, "output field destination");
      planned[part][found - segments.begin()].push_back(copy);
    }
  }
  std::sort(physical.begin(), physical.end());
  for (std::size_t i = 1; i < physical.size(); ++i)
    if (physical[i].first < physical[i - 1].second) common::throw_invalid("output segments physically overlap");
  // Validate every destination before writing any prefix gap or enqueuing DMA.
  for (int part = 0; part < 2; ++part) {
    auto& segments = part ? destinations.sm_segments : destinations.exp_segments;
    for (std::size_t i = 0; i < segments.size(); ++i)
      copy_payload_to_host(planned[part][i], segments[i].buffer, stream,
          segments[i].host_registration_offset, segments[i].host_registration_bytes, &stats);
  }
}
}  // namespace bftc::top::package
