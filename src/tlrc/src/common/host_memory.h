#pragma once
#include <cstddef>

namespace tlrc::common {
struct HostMemorySnapshot {
  std::size_t total_bytes = 0;
  std::size_t system_available_bytes = 0;
  std::size_t available_bytes = 0;
  bool cgroup_limited = false;
};
// Available physical RAM, further constrained by visible cgroup limits on Linux.
// This is admission evidence, not a guarantee that a pinned allocation succeeds.
HostMemorySnapshot query_host_memory();
std::size_t constrained_host_available(std::size_t available, std::size_t limit,
                                       std::size_t used);
void require_host_memory(std::size_t additional_bytes, const char* phase);
}  // namespace tlrc::common
