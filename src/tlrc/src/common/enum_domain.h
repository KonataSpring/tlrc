#pragma once

#include "common/common_internal.h"
#include <utility>

namespace tlrc::common {

// Private, allocation-free domain mechanics; each owner defines its own values.
template <typename Enum, std::size_t N>
constexpr bool enum_contains(const std::pair<const char*, Enum> (&domain)[N], Enum value) {
  for (const auto& entry : domain) if (entry.second == value) return true;
  return false;
}

template <typename Enum, std::size_t N>
void require_enum(const std::pair<const char*, Enum> (&domain)[N], Enum value,
                  const char* field) {
  if (!enum_contains(domain, value)) throw_invalid(std::string(field) + " is invalid or unsupported");
}

}  // namespace tlrc::common
