#include "top/tensor_view_internal.h"
#include "top/planner/representation.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bftc::top::package {
namespace {

inline bool selection_requests_all(const DecompressSelection& sel) {
  return sel.decompress_all != 0;
}

template <typename View>
void validate_tensor_view_common(
    const View& view,
    int expected_gpu,
    const char* kind) {
  TensorInfo info;
  info.name = view.name;
  info.tensor_index = view.tensor_index;
  info.layer_name = view.layer_name;
  info.precision = view.precision;
  info.layout = view.layout;
  info.storage_byte_offset = 0;
  info.storage_byte_size = view.storage_byte_size;

  validate_tensor_layout(info);
  const std::string kind_string(kind);
  if (info.name.empty()) {
    common::throw_invalid(kind_string + " name must not be empty");
  }

  const auto storage_elem_bytes = storage_element_size(info.precision);
  const auto required_storage_elems = info.layout.required_storage_elems();
  const std::string required_storage_what = kind_string + " required storage bytes";
  const auto required_storage_bytes = common::checked_mul(
      required_storage_elems,
      storage_elem_bytes,
      required_storage_what.c_str());

  if (info.storage_byte_size < required_storage_bytes) {
    common::throw_invalid(
        kind_string + " '" + info.name +
        "' storage_byte_size is smaller than required storage bytes");
  }
  if (info.layout.numel() == 0 && info.storage_byte_size != 0) {
    common::throw_invalid(
        kind_string + " '" + info.name +
        "' must set storage_byte_size=0 when layout.numel()==0");
  }

  if (info.storage_byte_size != 0 || view.ptr != nullptr) {
    (void)common::detect_memory_location(
        view.ptr,
        view.storage_byte_size,
        kind,
        expected_gpu);
  }
}

template <typename View>
void validate_unique_tensor_indices(
    const std::vector<View>& views,
    const char* label) {
  std::vector<std::size_t> tensor_indices;
  tensor_indices.reserve(views.size());
  for (const auto& view : views) {
    tensor_indices.push_back(view.tensor_index);
  }

  std::sort(tensor_indices.begin(), tensor_indices.end());
  for (std::size_t i = 1; i < tensor_indices.size(); ++i) {
    if (tensor_indices[i] == tensor_indices[i - 1]) {
      common::throw_invalid(std::string(label) + " tensor_index values must be unique");
    }
  }
}

bool output_layout_matches_package_layout(
    const TensorLayout& output,
    const TensorLayout& package) {
  if (output.rank != package.rank ||
      output.is_contiguous != package.is_contiguous) {
    return false;
  }
  for (int axis = 0; axis < package.rank; ++axis) {
    if (output.sizes[axis] != package.sizes[axis] ||
        output.strides[axis] != package.strides[axis]) {
      return false;
    }
  }
  return true;
}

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

} // namespace

void validate_tensor_layout(const TensorInfo& info) {
  if (info.layout.rank <= 0 || info.layout.rank > TensorLayout::kMaxRank) {
    common::throw_invalid("tensor '" + info.name + "' has invalid rank");
  }

  for (int i = 0; i < info.layout.rank; ++i) {
    if (info.layout.sizes[i] < 0) {
      common::throw_invalid("tensor '" + info.name + "' has negative size");
    }
    if (info.layout.strides[i] < 0) {
      common::throw_invalid("tensor '" + info.name + "' has negative stride");
    }
  }

  if (info.layout.storage_offset < 0) {
    common::throw_invalid("tensor '" + info.name + "' has negative storage_offset");
  }
}

void validate_codec_options(const CodecOptions& opts) {
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
    case CodecAlgorithm::BITCOMP:
    case CodecAlgorithm::CASCADED:
    case CodecAlgorithm::GDEFLATE:
    case CodecAlgorithm::DEFLATE:
    case CodecAlgorithm::LZ4:
    case CodecAlgorithm::SNAPPY:
    case CodecAlgorithm::ZSTD:
      break;
    default:
      common::throw_invalid("codec_opts.algorithm is invalid");
  }
  switch (opts.data_type) {
    case DataType::CHAR:
    case DataType::UCHAR:
    case DataType::SHORT:
    case DataType::USHORT:
    case DataType::INT:
    case DataType::UINT:
    case DataType::LONGLONG:
    case DataType::ULONGLONG:
    case DataType::FLOAT16:
    case DataType::FLOAT8_E4M3:
      break;
    default:
      common::throw_invalid("codec_opts.data_type is invalid");
  }
  switch (opts.ans_scheme) {
    case ANSCompressionType::AUTO:
    case ANSCompressionType::RANS:
      break;
    default:
      common::throw_invalid("codec_opts.ans_scheme is invalid");
  }
  switch (opts.checksum_mode) {
    case ChecksumPolicy::NO_CHECKSUM:
    case ChecksumPolicy::COMPUTE_AND_VERIFY:
      break;
    default:
      common::throw_invalid("codec_opts.checksum_mode is invalid");
  }
  switch (opts.bitstream_mode) {
    case BitstreamKind::NVCOMP_NATIVE:
    case BitstreamKind::RAW:
      break;
    default:
      common::throw_invalid("codec_opts.bitstream_mode is invalid");
  }
  if (opts.chunk_size == 0) {
    common::throw_invalid("codec_opts.chunk_size must be > 0");
  }
  if (opts.cascaded_internal_chunk_bytes <= 0) {
    common::throw_invalid("codec_opts.cascaded_internal_chunk_bytes must be > 0");
  }
  if (opts.cascaded_rles < 0) {
    common::throw_invalid("codec_opts.cascaded_rles must be >= 0");
  }
  if (opts.cascaded_deltas < 0) {
    common::throw_invalid("codec_opts.cascaded_deltas must be >= 0");
  }
  if (opts.cascaded_use_bp != 0 && opts.cascaded_use_bp != 1) {
    common::throw_invalid("codec_opts.cascaded_use_bp must be 0 or 1");
  }
  if (opts.sort_before_hw_decompress != 0 && opts.sort_before_hw_decompress != 1) {
    common::throw_invalid("codec_opts.sort_before_hw_decompress must be 0 or 1");
  }
  if (opts.bitcomp_algorithm < 0 || opts.bitcomp_algorithm > 1) {
    common::throw_invalid("codec_opts.bitcomp_algorithm must be 0 or 1");
  }
  if (opts.deflate_algorithm < 0 || opts.deflate_algorithm > 5) {
    common::throw_invalid("codec_opts.deflate_algorithm must be in [0, 5]");
  }
  if (opts.gdeflate_algorithm < 0 || opts.gdeflate_algorithm > 5) {
    common::throw_invalid("codec_opts.gdeflate_algorithm must be in [0, 5]");
  }
  const std::string backend = common::lower_ascii(opts.decompress_backend);
  if (!(backend.empty() || backend == "default" || backend == "cuda" || backend == "gpu" ||
        backend == "hardware" || backend == "hw" || backend == "de" ||
        backend == "cpu" || backend == "hybrid")) {
    common::throw_invalid(
        "codec_opts.decompress_backend must be one of: default/cuda/gpu/hardware/hw/de/cpu/hybrid");
  }
}

void validate_decompress_selection(const DecompressSelection& sel) {
  if (sel.decompress_all != 0 && sel.decompress_all != 1) {
    common::throw_invalid("selection.decompress_all must be 0 or 1");
  }
  if (sel.decompress_all == 0 && sel.tensor_names.empty() && sel.layer_names.empty() && sel.tensor_indices.empty()) {
    common::throw_invalid("selection must specify tensor_names, layer_names, or tensor_indices when decompress_all=0");
  }
  if (sel.decompress_all == 1 && (!sel.tensor_names.empty() || !sel.layer_names.empty() || !sel.tensor_indices.empty())) {
    common::throw_invalid("selection.tensor_names, selection.layer_names, and selection.tensor_indices must be empty when decompress_all=1");
  }
}

top::planner::SelectionMatchSummary collect_selected_descriptors(
    const CompressionPackageMeta& meta,
    const DecompressSelection& sel) {
  top::planner::SelectionMatchSummary out;
  const bool select_all = selection_requests_all(sel);

  std::unordered_set<std::string> wanted_tensors(
      sel.tensor_names.begin(), sel.tensor_names.end());
  std::unordered_set<std::string> wanted_layers(
      sel.layer_names.begin(), sel.layer_names.end());
  std::unordered_set<std::size_t> wanted_indices(
      sel.tensor_indices.begin(), sel.tensor_indices.end());

  std::unordered_set<std::string> matched_tensors;
  std::unordered_set<std::string> matched_layers;
  std::unordered_set<std::size_t> matched_indices;

  out.selected_descs.reserve(meta.tensors.size());

  for (const auto& desc : meta.tensors) {
    const bool name_match = wanted_tensors.find(desc.name) != wanted_tensors.end();
    const bool layer_match = !desc.layer_name.empty() &&
                             wanted_layers.find(desc.layer_name) != wanted_layers.end();
    const bool index_match = wanted_indices.find(desc.tensor_index) != wanted_indices.end();

    if (name_match) matched_tensors.insert(desc.name);
    if (layer_match) matched_layers.insert(desc.layer_name);
    if (index_match) matched_indices.insert(desc.tensor_index);

    const bool wanted = select_all || name_match || layer_match || index_match;
    if (!wanted) continue;
    out.compact_output_bytes = common::checked_add(
        out.compact_output_bytes,
        desc.source_storage_byte_size,
        "selected compact output bytes");
    out.selected_descs.push_back(&desc);
  }

  if (out.selected_descs.empty()) {
    common::throw_invalid("decompress selection matched no tensors in package meta");
  }

  if (!select_all) {
    for (const auto& name : wanted_tensors) {
      if (matched_tensors.find(name) == matched_tensors.end()) {
        common::throw_invalid("selection.tensor_names contains an unmatched tensor name: " + name);
      }
    }
    for (const auto& layer : wanted_layers) {
      if (matched_layers.find(layer) == matched_layers.end()) {
        common::throw_invalid("selection.layer_names contains an unmatched layer name: " + layer);
      }
    }
    for (const auto idx : wanted_indices) {
      if (matched_indices.find(idx) == matched_indices.end()) {
        common::throw_invalid("selection.tensor_indices contains an unmatched tensor_index: " + std::to_string(idx));
      }
    }
  }

  return out;
}

void validate_split_merge_options(const SplitMergeOptions& opts) {
  if (opts.gpu < 0) {
    common::throw_invalid("split_merge_opts.gpu must be >= 0");
  }
  if (opts.use_default_stream != 0 && opts.use_default_stream != 1) {
    common::throw_invalid("split_merge_opts.use_default_stream must be 0 or 1");
  }
}

void validate_scheduler_options(const SchedulerOptions& opts) {
  if (opts.workspace_reuse != 0 && opts.workspace_reuse != 1) {
    common::throw_invalid("scheduler_opts.workspace_reuse must be 0 or 1");
  }
  if (opts.pinned_host_outputs != 0 && opts.pinned_host_outputs != 1) {
    common::throw_invalid("scheduler_opts.pinned_host_outputs must be 0 or 1");
  }
  if (opts.use_default_stream != 0 && opts.use_default_stream != 1) {
    common::throw_invalid("scheduler_opts.use_default_stream must be 0 or 1");
  }
  if (!(opts.batch_memory_fraction > 0.0 && opts.batch_memory_fraction <= 1.0)) {
    common::throw_invalid("scheduler_opts.batch_memory_fraction must be in (0, 1]");
  }
  switch (opts.execution_mode) {
    case ExecutionMode::SEQUENTIAL:
    case ExecutionMode::SINGLE_STREAM:
    case ExecutionMode::MULTI_STREAM:
      break;
    default:
      common::throw_invalid("scheduler_opts.execution_mode must be SEQUENTIAL, SINGLE_STREAM, or MULTI_STREAM");
  }
  switch (opts.batched_codec_backend) {
    case BatchedCodecBackend::HIGH_LEVEL:
    case BatchedCodecBackend::LOW_LEVEL:
      break;
    default:
      common::throw_invalid("scheduler_opts.batched_codec_backend must be HIGH_LEVEL or LOW_LEVEL");
  }
}

void validate_compress_tensor_views_request(const CompressTensorViewsRequest& req) {
  if (!common::is_valid_memory_location(req.output_location)) {
    common::throw_invalid("output_location must be HOST or DEVICE");
  }
  if (req.tensors.empty()) {
    common::throw_invalid("tensors must not be empty");
  }

  top::planner::validate_compression_mode(req.compression_mode);
  if (req.compression_mode != CompressionMode::NONE) validate_codec_options(req.codec_opts);
  validate_split_merge_options(req.split_merge_opts);
  validate_scheduler_options(req.scheduler_opts);
  validate_unique_tensor_indices(req.tensors, "tensors_split_compress");

  for (const auto& tensor : req.tensors) {
    validate_tensor_view_common(tensor, req.split_merge_opts.gpu, "tensor view");
    if (!top::planner::uses_split(req.compression_mode)) {
      common::validate_range_within(top::planner::raw_part_offset(tensor.precision, tensor.layout),
          top::planner::raw_part_bytes(tensor.precision, tensor.layout, tensor.storage_byte_size),
          tensor.storage_byte_size, "raw input tensor extent");
    }
    if (req.compression_mode == CompressionMode::DIRECT) {
      const auto type = top::planner::direct_codec_data_type(req.codec_opts.algorithm, tensor.precision);
      const std::size_t width = type == DataType::UINT ? 4 :
          (type == DataType::USHORT || type == DataType::FLOAT16) ? 2 : 1;
      if (req.codec_opts.chunk_size % width || tensor.storage_byte_size % width) {
        common::throw_invalid("DIRECT chunk size and storage size must be multiples of codec element width");
      }
    }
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
  if (meta.compression_mode != CompressionMode::NONE) validate_codec_options(meta.codec_opts);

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

void validate_decompress_into_tensor_views_request(
    const DecompressIntoTensorViewsRequest& req) {
  validate_split_merge_options(req.split_merge_opts);
  validate_scheduler_options(req.scheduler_opts);
  validate_decompress_selection(req.selection);
  validate_compression_package_meta(req.package.meta);

  (void)common::detect_memory_location(
      req.package.exp_payload.ptr,
      req.package.exp_payload.bytes,
      "package.exp_payload.ptr",
      req.split_merge_opts.gpu);
  (void)common::detect_memory_location(
      req.package.sm_payload.ptr,
      req.package.sm_payload.bytes,
      "package.sm_payload.ptr",
      req.split_merge_opts.gpu);

  if (req.package.exp_payload.bytes < req.package.meta.exp_payload_bytes) {
    common::throw_invalid("package.exp_payload.bytes is smaller than meta.exp_payload_bytes");
  }
  if (req.package.sm_payload.bytes < req.package.meta.sm_payload_bytes) {
    common::throw_invalid("package.sm_payload.bytes is smaller than meta.sm_payload_bytes");
  }

  validate_unique_tensor_indices(req.outputs, "tensors_decompress_merge");
  for (const auto& output : req.outputs) {
    validate_tensor_view_common(output, req.split_merge_opts.gpu, "output tensor view");
  }

  const auto prepared = get_prepared_decompress_plan(req.package.meta, req.selection);
  if (prepared.plan->tasks.size() != req.outputs.size()) {
    common::throw_invalid(
        "tensors_decompress_merge requires outputs to match the selected tensor count exactly");
  }

  std::unordered_map<std::size_t, const TensorOutputView*> outputs_by_index;
  outputs_by_index.reserve(req.outputs.size());
  for (const auto& output : req.outputs) {
    outputs_by_index.emplace(output.tensor_index, &output);
  }

  for (const auto& prepared_task : prepared.plan->tasks) {
    const auto& desc = prepared_task.desc;
    const auto it = outputs_by_index.find(desc.tensor_index);
    if (it == outputs_by_index.end()) {
      common::throw_invalid(
          "tensors_decompress_merge is missing an output tensor for tensor_index " +
          std::to_string(desc.tensor_index));
    }

    const auto& output = *it->second;
    if (!top::planner::uses_split(req.package.meta.compression_mode)) {
      common::validate_range_within(top::planner::raw_part_offset(output.precision, output.layout),
          desc.exp_logical_bytes, output.storage_byte_size, "raw output tensor extent");
    }
    if (output.precision != desc.precision) {
      common::throw_invalid(
          "output tensor precision does not match package meta for tensor_index " +
          std::to_string(desc.tensor_index));
    }
    if (!top::planner::uses_split(req.package.meta.compression_mode) && !desc.layout.is_contiguous &&
        (output.layout.storage_offset != desc.layout.storage_offset ||
         output.storage_byte_size < desc.source_storage_byte_size)) {
      common::throw_invalid("NONE/DIRECT restore requires the original storage offset and sufficient storage span");
    }
    if (!output_layout_matches_package_layout(output.layout, desc.layout)) {
      common::throw_invalid(
          "output tensor layout does not match package meta for tensor_index " +
          std::to_string(desc.tensor_index));
    }
  }
}

} // namespace bftc::top::package
