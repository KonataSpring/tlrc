#include "top/package/segments.h"
#include "common/memory.h"
#include <algorithm>
#include <unordered_set>

namespace tlrc::top::package {
namespace {
std::vector<MemoryLocation> validate_segments(
    const std::vector<PayloadSegment>& segments, std::size_t section_bytes, int gpu) {
  std::vector<MemoryLocation> locations;
  locations.reserve(segments.size());
  std::size_t previous_end = 0;
  for (const auto& segment : segments) {
    if (segment.offset < previous_end) common::throw_invalid("payload segments must be ordered and nonoverlapping");
    common::validate_range_within(segment.offset, segment.buffer.bytes, section_bytes, "payload segment");
    common::checked_add(segment.host_registration_offset, segment.buffer.bytes, "host registration range");
    const auto location = common::detect_memory_location(segment.buffer.ptr, segment.buffer.bytes, "payload segment", gpu);
    if (location != MemoryLocation::HOST && segment.host_registration_bytes)
      common::throw_invalid("host registration boundaries require HOST payload");
    locations.push_back(location);
    previous_end = segment.offset + segment.buffer.bytes;
  }
  return locations;
}
std::vector<MemoryLocation> validate_payload_source(
    const OwnedBuffer& flat, const std::optional<std::vector<PayloadSegment>>& segments,
    std::size_t section_bytes, int gpu) {
  if (!segments) {
    if (flat.bytes < section_bytes) common::throw_invalid("package payload is smaller than metadata section");
    return {common::detect_memory_location(flat.ptr, flat.bytes, "package payload", gpu)};
  }
  if (flat.ptr || flat.bytes) common::throw_invalid("a section cannot use flat and segmented payloads together");
  return validate_segments(*segments, section_bytes, gpu);
}

std::unordered_set<std::size_t> validate_discarded_indices(
    const TlrPackageMeta& meta, const std::vector<std::size_t>& indices) {
  std::unordered_set<std::size_t> discarded;
  for (auto index : indices) {
    if (!discarded.insert(index).second || std::none_of(meta.tensors.begin(),
        meta.tensors.end(), [&](const auto& desc) { return desc.tensor_index == index; }))
      common::throw_invalid("invalid or duplicate discarded tensor index");
  }
  return discarded;
}
}  // namespace

PayloadSourceResolver::PayloadSourceResolver(const TlrPackage& package, int gpu)
    : package_(package) {
  locations_[0] = validate_payload_source(package.exp_payload, package.exp_segments, package.meta.exp_payload_bytes, gpu);
  locations_[1] = validate_payload_source(package.sm_payload, package.sm_segments, package.meta.sm_payload_bytes, gpu);
  (void)validate_discarded_indices(package.meta, package.discarded_tensor_indices);
}

PayloadSpan PayloadSourceResolver::resolve(
    const TensorPartDescriptor& desc, PackagePayloadKind part) const {
  const auto& package = package_;
  if (std::find(package.discarded_tensor_indices.begin(), package.discarded_tensor_indices.end(),
                desc.tensor_index) != package.discarded_tensor_indices.end())
    common::throw_invalid("selected tensor was discarded from this package");
  const bool exp = part == PackagePayloadKind::EXP;
  const auto bytes = exp ? desc.exp_stored_bytes : desc.sm_stored_bytes;
  if (!bytes) return {};
  const auto offset = exp ? desc.exp_payload_offset : desc.sm_payload_offset;
  const auto& segments = exp ? package.exp_segments : package.sm_segments;
  const OwnedBuffer* buffer = exp ? &package.exp_payload : &package.sm_payload;
  std::size_t displacement = offset, registration_offset = 0, registration_bytes = 0;
  std::size_t source_index = 0;
  if (segments) {
    auto found = std::upper_bound(segments->begin(), segments->end(), offset,
        [](std::size_t value, const PayloadSegment& segment) { return value < segment.offset; });
    if (found == segments->begin()) common::throw_invalid("stored field has no payload segment");
    --found;
    source_index = static_cast<std::size_t>(found - segments->begin());
    buffer = &found->buffer;
    displacement = offset - found->offset;
    registration_offset = common::checked_add(found->host_registration_offset, displacement, "host segment offset");
    registration_bytes = found->host_registration_bytes;
  }
  common::validate_range_within(displacement, bytes, buffer->bytes, "stored field must fit within one payload segment");
  const auto* ptr = static_cast<const std::uint8_t*>(buffer->ptr) + displacement;
  const bool host = locations_[exp ? 0 : 1][source_index] == MemoryLocation::HOST;
  return {ptr, bytes, host, registration_offset, registration_bytes,
          buffer->ptr, std::max<std::size_t>(1, package.meta.payload_alignment)};
}
void copy_to_payload_destinations(const TlrPackageMeta& meta, PayloadDestinations& destinations,
    const std::vector<PayloadCopy>& exp, const std::vector<PayloadCopy>& sm,
    cudaStream_t stream, int gpu, PayloadTransferStats& stats) {
  const auto discarded = validate_discarded_indices(meta, destinations.discarded_tensor_indices);
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> physical;
  std::vector<std::vector<PayloadCopy>> planned[2];
  for (int part = 0; part < 2; ++part) {
    auto& segments = part ? destinations.sm_segments : destinations.exp_segments;
    const auto bytes = part ? meta.sm_payload_bytes : meta.exp_payload_bytes;
    validate_segments(segments, bytes, gpu);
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
}  // namespace tlrc::top::package
