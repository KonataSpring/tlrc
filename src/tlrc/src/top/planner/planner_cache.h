#pragma once

#include "tlrc/tlrc.h"

#include <cstddef>
#include <string>

namespace tlrc::top::planner {

inline void append_planner_cache_field(std::string& out, std::size_t value) {
  out += std::to_string(value);
  out.push_back('|');
}







inline std::string make_planner_workspace_cache_key(
    std::size_t num_chunks,
    std::size_t max_chunk_bytes,
    std::size_t max_total_uncompressed_bytes) {
  std::string out;
  out.reserve(80);
  append_planner_cache_field(out, num_chunks);
  append_planner_cache_field(out, max_chunk_bytes);
  append_planner_cache_field(out, max_total_uncompressed_bytes);
  return out;
}



} // namespace tlrc::top::planner
