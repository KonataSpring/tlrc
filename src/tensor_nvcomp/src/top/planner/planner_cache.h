#pragma once

#include "tensor_nvcomp.h"

#include <cstddef>
#include <string>

namespace tensor_nvcomp::top::planner {

inline void append_planner_cache_field(std::string& out, std::size_t value) {
  out += std::to_string(value);
  out.push_back('|');
}

inline void append_planner_cache_field(std::string& out, int value) {
  out += std::to_string(value);
  out.push_back('|');
}

inline void append_planner_cache_field(std::string& out, const std::string& value) {
  out += value;
  out.push_back('|');
}

inline std::string make_planner_codec_cache_prefix(const CodecOptions& opts) {
  std::string out;
  out.reserve(160);
  append_planner_cache_field(out, static_cast<int>(opts.algorithm));
  append_planner_cache_field(out, static_cast<int>(opts.data_type));
  append_planner_cache_field(out, opts.chunk_size);
  append_planner_cache_field(out, opts.cascaded_internal_chunk_bytes);
  append_planner_cache_field(out, opts.cascaded_rles);
  append_planner_cache_field(out, opts.cascaded_deltas);
  append_planner_cache_field(out, opts.cascaded_use_bp);
  append_planner_cache_field(out, opts.bitcomp_algorithm);
  append_planner_cache_field(out, opts.deflate_algorithm);
  append_planner_cache_field(out, opts.gdeflate_algorithm);
  append_planner_cache_field(out, static_cast<int>(opts.ans_scheme));
  append_planner_cache_field(out, static_cast<int>(opts.checksum_mode));
  append_planner_cache_field(out, static_cast<int>(opts.bitstream_mode));
  append_planner_cache_field(out, opts.decompress_backend);
  append_planner_cache_field(out, opts.sort_before_hw_decompress);
  return out;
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

inline std::string make_planner_high_level_bound_cache_key(
    const CodecOptions& codec_opts,
    std::size_t bytes) {
  std::string out = make_planner_codec_cache_prefix(codec_opts);
  append_planner_cache_field(out, bytes);
  return out;
}

} // namespace tensor_nvcomp::top::planner
