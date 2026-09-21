#include "top/package/validation.h"
#include "top/tensor_layout.h"
#include "top/planner/representation.h"
#include "nvcomp_codec/common/codec_validation.h"
#include <algorithm>
#include <unordered_set>
namespace bftc::top::package {
namespace {
std::size_t align_low_level_payload_offset(std::size_t value) {
  constexpr std::size_t kAlignment = 8;
  const std::size_t remainder = value % kAlignment;
  if (remainder == 0) {
    return value;
  }
  return common::checked_add(value, kAlignment - remainder, "low-level packed payload alignment");
}

std::size_t expected_low_level_subchunk_count(
    std::size_t bytes,
    std::size_t chunk_size) {
  if (bytes == 0) {
    return 0;
  }
  const std::size_t effective_chunk_size = std::max<std::size_t>(chunk_size, 1);
  return 1 + ((bytes - 1) / effective_chunk_size);
}

std::size_t low_level_packed_bytes_from_sizes(
    const std::vector<std::uint32_t>& compressed_sizes) {
  std::size_t bytes = align_low_level_payload_offset(
      common::checked_add(
          sizeof(std::uint32_t),
          common::checked_mul(
              compressed_sizes.size(),
              sizeof(std::uint32_t),
              "low-level packed header bytes"),
          "low-level packed header bytes"));
  for (const std::uint32_t size : compressed_sizes) {
    if (size == 0) {
      common::throw_invalid("low-level packed sub-chunk compressed size must be > 0");
    }
    bytes = align_low_level_payload_offset(bytes);
    bytes = common::checked_add(
        bytes,
        static_cast<std::size_t>(size),
        "low-level packed payload bytes");
  }
  return bytes;
}


}
void validate_compression_package_meta(const CompressionPackageMeta& meta) {
  if (meta.version != kCompressionPackageVersion) {
    common::throw_invalid("package meta version must be 6 (compression modes); regenerate older packages");
  }
  if (meta.tensor_count != meta.tensors.size()) {
    common::throw_invalid("package meta tensor_count does not match tensor descriptor count");
  }
  if (meta.payload_alignment <= 0) {
    common::throw_invalid("package meta payload_alignment must be > 0");
  }
  if (meta.payload_alignment != 1 && meta.payload_alignment != 8) {
    common::throw_invalid(
        "package meta payload_alignment must be 1 or 8");
  }
  top::planner::validate_compression_mode(meta.compression_mode);
  if (meta.compression_mode != CompressionMode::NONE) nvcomp_codec::validate_codec_options(meta.codec_opts);

  std::vector<std::size_t> tensor_indices;
  tensor_indices.reserve(meta.tensors.size());
  std::vector<std::pair<std::size_t, std::size_t>> exp_ranges;
  std::vector<std::pair<std::size_t, std::size_t>> sm_ranges;
  std::vector<std::pair<std::size_t, std::size_t>> source_ranges;
  exp_ranges.reserve(meta.tensors.size());
  sm_ranges.reserve(meta.tensors.size());
  source_ranges.reserve(meta.tensors.size());
  bool have_exp_backend = false;
  BatchedCodecBackend package_exp_backend = BatchedCodecBackend::LOW_LEVEL;

  for (const auto& t : meta.tensors) {
    validate_tensor_layout(TensorInfo{t.name, t.tensor_index, t.layer_name, t.precision, t.layout,
                                     t.source_storage_byte_offset, t.source_storage_byte_size});
    if (t.name.empty()) {
      common::throw_invalid("package meta tensor name must not be empty");
    }
    const auto expected_exp_kind = top::planner::compresses_part(meta.compression_mode, PackagePayloadKind::EXP)
        ? StoredPartKind::COMPRESSED : StoredPartKind::RAW;
    const auto expected_sm_kind = top::planner::compresses_part(meta.compression_mode, PackagePayloadKind::SM)
        ? StoredPartKind::COMPRESSED : StoredPartKind::RAW;
    if (t.exp_storage_kind != expected_exp_kind || t.sm_storage_kind != expected_sm_kind) {
      common::throw_invalid("part storage kinds do not match compression_mode");
    }
    const auto expected_type = meta.compression_mode == CompressionMode::DIRECT
        ? top::planner::direct_codec_data_type(meta.codec_opts.algorithm, t.precision) : DataType::CHAR;
    if (t.exp_codec_data_type != expected_type ||
        t.direct_byte_fallback != (meta.compression_mode == CompressionMode::DIRECT &&
            top::planner::direct_byte_fallback(meta.codec_opts.algorithm, t.precision))) {
      common::throw_invalid("descriptor codec type/fallback does not match representation");
    }
    const auto storage_elem_bytes = storage_element_size(t.precision);
    const auto required_storage_elems = t.layout.required_storage_elems();
    const auto required_storage_bytes = common::checked_mul(required_storage_elems, storage_elem_bytes, "required tensor storage bytes");
    if (t.source_storage_byte_size < required_storage_bytes) {
      common::throw_invalid("tensor source storage bytes are smaller than layout requires");
    }

    const auto enc = split_encoding_for_precision(t.precision);
    const auto expected_exp_logical_bytes = top::planner::uses_split(meta.compression_mode)
        ? enc.exp_bytes(t.layout.numel()) : top::planner::raw_part_bytes(t.precision, t.layout, t.source_storage_byte_size);
    const auto expected_sm_logical_bytes = top::planner::uses_split(meta.compression_mode)
        ? enc.sm_bytes(t.layout.numel()) : 0;
    if (t.exp_logical_bytes != expected_exp_logical_bytes) {
      common::throw_invalid("tensor exp_logical_bytes does not match precision/layout");
    }
    if (t.sm_logical_bytes != expected_sm_logical_bytes) {
      common::throw_invalid("tensor sm_logical_bytes does not match precision/layout");
    }
    if (t.layout.numel() == 0 && t.source_storage_byte_size != 0) {
      common::throw_invalid("drop_span mode requires source_storage_byte_size == 0 when tensor layout.numel() == 0");
    }
    const auto validate_part = [&](StoredPartKind kind, BatchedCodecBackend backend,
        std::size_t logical, std::size_t stored, const std::vector<std::uint32_t>& sizes) {
      if (backend != BatchedCodecBackend::HIGH_LEVEL && backend != BatchedCodecBackend::LOW_LEVEL) {
        common::throw_invalid("invalid part codec backend");
      }
      if (kind == StoredPartKind::RAW) {
        if (stored != logical || !sizes.empty()) common::throw_invalid("invalid RAW part size/sidecar");
        return;
      }
      if (logical == 0) {
        if (stored != 0 || !sizes.empty()) common::throw_invalid("nonempty compressed storage for empty part");
        return;
      }
      if (stored == 0) common::throw_invalid("empty compressed storage for nonempty part");
      if (!have_exp_backend) { package_exp_backend = backend; have_exp_backend = true; }
      else if (package_exp_backend != backend) common::throw_invalid("package requires a uniform codec backend");
      if (backend == BatchedCodecBackend::HIGH_LEVEL) {
        if (!sizes.empty()) common::throw_invalid("HIGH_LEVEL part must not contain LOW_LEVEL sidecar");
      } else {
        if (sizes.size() != expected_low_level_subchunk_count(logical, meta.codec_opts.chunk_size) ||
            stored != low_level_packed_bytes_from_sizes(sizes)) {
          common::throw_invalid("LOW_LEVEL part sidecar does not match logical/stored bytes");
        }
      }
    };
    validate_part(t.exp_storage_kind, t.exp_codec_backend, t.exp_logical_bytes,
        t.exp_stored_bytes, t.exp_low_level_subchunk_compressed_sizes);
    validate_part(t.sm_storage_kind, t.sm_codec_backend, t.sm_logical_bytes,
        t.sm_stored_bytes, t.sm_low_level_subchunk_compressed_sizes);
    if (meta.compression_mode == CompressionMode::DIRECT) {
      const auto type = t.exp_codec_data_type;
      const std::size_t width = type == DataType::UINT ? 4 :
          (type == DataType::USHORT || type == DataType::FLOAT16) ? 2 : 1;
      if (t.exp_logical_bytes % width || meta.codec_opts.chunk_size % width) {
        common::throw_invalid("DIRECT payload/chunk size is not codec-element aligned");
      }
    }
    common::validate_range_within(
        t.exp_payload_offset,
        t.exp_stored_bytes,
        meta.exp_payload_bytes,
        "tensor exp payload range");
    if (t.exp_storage_kind == StoredPartKind::COMPRESSED && t.exp_stored_bytes != 0 &&
        (t.exp_payload_offset % static_cast<std::size_t>(meta.payload_alignment)) != 0) {
      common::throw_invalid("tensor exp payload offset does not satisfy payload_alignment");
    }
    common::validate_range_within(
        t.sm_payload_offset,
        t.sm_stored_bytes,
        meta.sm_payload_bytes,
        "tensor sm payload range");
    if (t.sm_storage_kind == StoredPartKind::COMPRESSED && t.sm_stored_bytes != 0 &&
        t.sm_payload_offset % static_cast<std::size_t>(meta.payload_alignment) != 0) {
      common::throw_invalid("SM payload offset does not satisfy payload_alignment");
    }
    common::validate_range_within(
        t.source_storage_byte_offset,
        t.source_storage_byte_size,
        meta.original_packed_storage_bytes,
        "tensor source storage range");

    if (t.exp_stored_bytes != 0) {
      exp_ranges.emplace_back(
          t.exp_payload_offset,
          common::checked_add(t.exp_payload_offset, t.exp_stored_bytes, "tensor exp payload end"));
    }
    if (t.sm_stored_bytes != 0) {
      sm_ranges.emplace_back(
          t.sm_payload_offset,
          common::checked_add(t.sm_payload_offset, t.sm_stored_bytes, "tensor sm payload end"));
    }
    if (t.source_storage_byte_size != 0) {
      source_ranges.emplace_back(
          t.source_storage_byte_offset,
          common::checked_add(t.source_storage_byte_offset, t.source_storage_byte_size, "tensor source storage end"));
    }
    tensor_indices.push_back(t.tensor_index);
  }

  std::sort(tensor_indices.begin(), tensor_indices.end());
  for (std::size_t i = 1; i < tensor_indices.size(); ++i) {
    if (tensor_indices[i] == tensor_indices[i - 1]) {
      common::throw_invalid("package meta tensor_index values must be unique");
    }
  }

  std::sort(exp_ranges.begin(), exp_ranges.end());
  for (std::size_t i = 1; i < exp_ranges.size(); ++i) {
    if (exp_ranges[i].first < exp_ranges[i - 1].second) {
      common::throw_invalid("tensor exp payload ranges overlap in package meta");
    }
  }

  std::sort(sm_ranges.begin(), sm_ranges.end());
  for (std::size_t i = 1; i < sm_ranges.size(); ++i) {
    if (sm_ranges[i].first < sm_ranges[i - 1].second) {
      common::throw_invalid("tensor sm payload ranges overlap in package meta");
    }
  }

  std::sort(source_ranges.begin(), source_ranges.end());
  for (std::size_t i = 1; i < source_ranges.size(); ++i) {
    if (source_ranges[i].first < source_ranges[i - 1].second) {
      common::throw_invalid("tensor source storage ranges overlap in package meta");
    }
  }

  if (!meta.payload_holes) {
    std::size_t exp_cursor = 0;
    for (const auto& r : exp_ranges) {
      if (r.first != exp_cursor) {
        common::throw_invalid("package meta exp payload descriptors must form a tightly packed layout without holes when payload_holes=false");
      }
      exp_cursor = r.second;
    }
    if (exp_cursor != meta.exp_payload_bytes) {
      common::throw_invalid("package meta exp payload descriptors do not cover exp_payload_bytes exactly when payload_holes=false");
    }

    std::size_t sm_cursor = 0;
    for (const auto& r : sm_ranges) {
      if (r.first != sm_cursor) {
        common::throw_invalid("package meta sm payload descriptors must form a tightly packed layout without holes when payload_holes=false");
      }
      sm_cursor = r.second;
    }
    if (sm_cursor != meta.sm_payload_bytes) {
      common::throw_invalid("package meta sm payload descriptors do not cover sm_payload_bytes exactly when payload_holes=false");
    }
  }
}

}
