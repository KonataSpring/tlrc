#pragma once
#include "bftc/bftc.h"
#include <cstddef>
#include <cstdint>

namespace bftc::top::execution {
// Exact-size, device-scoped leases. Cached windows have no outstanding DMA.
// One process-wide geometry: two windows at the effective per-operation size.
// A generation prevents late returns from restoring obsolete geometry or
// repopulating a cache that has been explicitly shut down.
std::uint64_t configure_pinned_input_windows(std::size_t window_bytes);
OwnedBuffer take_pinned_input_window(std::size_t bytes, std::uint64_t generation);
void cache_pinned_input_window(OwnedBuffer& buffer, std::uint64_t generation) noexcept;
void shutdown_pinned_input_windows();
std::size_t cached_pinned_input_window_bytes();
}  // namespace bftc::top::execution
