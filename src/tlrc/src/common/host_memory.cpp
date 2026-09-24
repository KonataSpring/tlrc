#include "common/host_memory.h"
#include "common/common_internal.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace tlrc::common {
std::size_t constrained_host_available(std::size_t available, std::size_t limit,
                                       std::size_t used) {
  return std::min(available, limit > used ? limit - used : 0);
}
#ifdef __linux__
namespace {
void apply_cgroup(HostMemorySnapshot& out, const std::filesystem::path& directory,
                  const char* limit_name, const char* used_name) {
  std::ifstream limits(directory / limit_name);
  std::string limit_text;
  if (!(limits >> limit_text) || limit_text == "max") return;
  std::size_t limit = 0;
  std::istringstream parser(limit_text);
  if (!(parser >> limit)) throw_runtime("invalid cgroup host memory limit");
  // v1 unlimited is commonly represented by a very large integer.
  if (limit > std::numeric_limits<std::size_t>::max() / 2) return;
  std::size_t used = 0;
  std::ifstream usage(directory / used_name);
  if (!(usage >> used)) throw_runtime("cannot read cgroup host memory usage");
  out.available_bytes = constrained_host_available(out.available_bytes, limit, used);
  out.cgroup_limited = true;
}
}
#endif
HostMemorySnapshot query_host_memory() {
  HostMemorySnapshot out;
#ifdef __linux__
  std::ifstream meminfo("/proc/meminfo");
  std::string line;
  bool have_available = false;
  while (std::getline(meminfo, line)) {
    std::istringstream row(line);
    std::string key;
    std::size_t kib = 0;
    if (!(row >> key >> kib)) continue;
    if (key == "MemTotal:") out.total_bytes = checked_mul(kib, 1024, "host memory total");
    if (key == "MemAvailable:") {
      out.system_available_bytes = checked_mul(kib, 1024, "host memory available");
      have_available = true;
    }
  }
  if (!have_available || !out.total_bytes) throw_runtime("cannot query available host memory");
  out.available_bytes = out.system_available_bytes;
  const std::filesystem::path root("/sys/fs/cgroup");
  apply_cgroup(out, root, "memory.max", "memory.current");
  std::ifstream membership("/proc/self/cgroup");
  while (std::getline(membership, line)) {
    if (line.rfind("0::/", 0) != 0) continue;
    auto relative = std::filesystem::path(line.substr(4)).lexically_normal();
    // Namespace paths outside the mounted hierarchy are not readable ancestors.
    if (!relative.empty() && *relative.begin() == "..") continue;
    while (!relative.empty() && relative != ".") {
      apply_cgroup(out, root / relative, "memory.max", "memory.current");
      relative = relative.parent_path();
    }
  }
  apply_cgroup(out, root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes");
#elif defined(_WIN32)
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  if (!GlobalMemoryStatusEx(&status)) throw_runtime("cannot query available host memory");
  out.total_bytes = static_cast<std::size_t>(status.ullTotalPhys);
  out.available_bytes = out.system_available_bytes = static_cast<std::size_t>(status.ullAvailPhys);
#else
  throw_runtime("host memory admission is unsupported on this operating system");
#endif
  return out;
}
void require_host_memory(std::size_t additional_bytes, const char* phase) {
  const auto memory = query_host_memory();
  if (additional_bytes > memory.available_bytes)
    throw_runtime(std::string("host memory admission failed at ") + phase +
        ": required_additional_bytes=" + std::to_string(additional_bytes) +
        ", available_bytes=" + std::to_string(memory.available_bytes));
}
}  // namespace tlrc::common
