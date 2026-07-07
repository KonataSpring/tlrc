#include "top/package/meta_binary.h"
#include "top/package/validation.h"
#include "top/tensor_view_ops.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tensor_cucomp {

namespace top::package {
namespace {

constexpr std::array<std::uint8_t, 8> kMetaBinaryMagic = {
    'T', 'N', 'C', 'M', 'E', 'T', 'A', '1'};
constexpr std::uint32_t kMetaBinaryFormatVersion = 4;

struct StringRef {
  std::uint32_t offset = 0;
  std::uint32_t size = 0;
};

struct DescriptorStringRefs {
  StringRef name;
  StringRef layer_name;
};

std::uint32_t to_u32_checked(std::size_t value, const char* what) {
  if (value > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
    common::throw_invalid(std::string(what) + " exceeds uint32 range for binary metadata");
  }
  return static_cast<std::uint32_t>(value);
}

void append_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  out.push_back(static_cast<std::uint8_t>(value & 0xffu));
  out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xffu));
  out.push_back(static_cast<std::uint8_t>((value >> 16) & 0xffu));
  out.push_back(static_cast<std::uint8_t>((value >> 24) & 0xffu));
}

void append_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) {
    out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffull));
  }
}

void append_i64(std::vector<std::uint8_t>& out, std::int64_t value) {
  append_u64(out, static_cast<std::uint64_t>(value));
}

void append_string_ref(std::vector<std::uint8_t>& out, StringRef ref) {
  append_u32(out, ref.offset);
  append_u32(out, ref.size);
}

std::uint32_t read_u32(const std::uint8_t*& cursor, const std::uint8_t* end) {
  if (static_cast<std::size_t>(end - cursor) < sizeof(std::uint32_t)) {
    common::throw_invalid("binary metadata truncated while reading uint32");
  }
  const auto value =
      static_cast<std::uint32_t>(cursor[0]) |
      (static_cast<std::uint32_t>(cursor[1]) << 8) |
      (static_cast<std::uint32_t>(cursor[2]) << 16) |
      (static_cast<std::uint32_t>(cursor[3]) << 24);
  cursor += sizeof(std::uint32_t);
  return value;
}

std::uint64_t read_u64(const std::uint8_t*& cursor, const std::uint8_t* end) {
  if (static_cast<std::size_t>(end - cursor) < sizeof(std::uint64_t)) {
    common::throw_invalid("binary metadata truncated while reading uint64");
  }

  std::uint64_t value = 0;
  for (int shift = 0; shift < 64; shift += 8) {
    value |= static_cast<std::uint64_t>(*cursor++) << shift;
  }
  return value;
}

std::int64_t read_i64(const std::uint8_t*& cursor, const std::uint8_t* end) {
  return static_cast<std::int64_t>(read_u64(cursor, end));
}

StringRef read_string_ref(const std::uint8_t*& cursor, const std::uint8_t* end) {
  return StringRef{read_u32(cursor, end), read_u32(cursor, end)};
}

StringRef add_string_to_table(
    const std::string& text,
    std::string& table,
    std::unordered_map<std::string, StringRef>& index) {
  const auto it = index.find(text);
  if (it != index.end()) {
    return it->second;
  }

  StringRef ref;
  ref.offset = to_u32_checked(table.size(), "string table offset");
  ref.size = to_u32_checked(text.size(), "string length");
  table.append(text);
  index.emplace(text, ref);
  return ref;
}

std::string read_string_from_table(
    const std::uint8_t* table_begin,
    std::size_t table_size,
    StringRef ref,
    const char* field_name) {
  if (static_cast<std::size_t>(ref.offset) > table_size ||
      static_cast<std::size_t>(ref.size) >
          table_size - static_cast<std::size_t>(ref.offset)) {
    common::throw_invalid(
        std::string("binary metadata string range is out of bounds for ") +
        field_name);
  }

  return std::string(
      reinterpret_cast<const char*>(table_begin + ref.offset),
      static_cast<std::size_t>(ref.size));
}

} // namespace

std::vector<std::uint8_t> serialize_compression_package_meta_binary_impl(
    const CompressionPackageMeta& meta) {
  validate_compression_package_meta(meta);

  std::string string_table;
  std::unordered_map<std::string, StringRef> string_index;
  const StringRef backend_ref = add_string_to_table(
      meta.codec_opts.decompress_backend,
      string_table,
      string_index);

  std::vector<DescriptorStringRefs> descriptor_refs;
  descriptor_refs.reserve(meta.tensors.size());
  for (const auto& desc : meta.tensors) {
    descriptor_refs.push_back(DescriptorStringRefs{
        add_string_to_table(desc.name, string_table, string_index),
        add_string_to_table(desc.layer_name, string_table, string_index)});
  }

  std::vector<std::uint8_t> out;
  out.reserve(256 + meta.tensors.size() * 256 + string_table.size());

  out.insert(out.end(), kMetaBinaryMagic.begin(), kMetaBinaryMagic.end());
  append_u32(out, kMetaBinaryFormatVersion);
  append_u32(out, 0);

  append_u32(out, static_cast<std::uint32_t>(meta.version));
  append_u32(out, meta.payload_holes ? 1u : 0u);
  append_u32(out, static_cast<std::uint32_t>(meta.payload_alignment));
  append_u64(out, static_cast<std::uint64_t>(meta.original_packed_storage_bytes));
  append_u64(out, static_cast<std::uint64_t>(meta.tensor_count));
  append_u64(out, static_cast<std::uint64_t>(meta.exp_payload_bytes));
  append_u64(out, static_cast<std::uint64_t>(meta.sm_payload_bytes));

  append_u32(out, static_cast<std::uint32_t>(meta.codec_opts.algorithm));
  append_u32(out, static_cast<std::uint32_t>(meta.codec_opts.data_type));
  append_u64(out, static_cast<std::uint64_t>(meta.codec_opts.chunk_size));
  append_u64(
      out,
      static_cast<std::uint64_t>(meta.codec_opts.cascaded_internal_chunk_bytes));
  append_u64(out, static_cast<std::uint64_t>(meta.codec_opts.cascaded_rles));
  append_u64(out, static_cast<std::uint64_t>(meta.codec_opts.cascaded_deltas));
  append_u64(out, static_cast<std::uint64_t>(meta.codec_opts.cascaded_use_bp));
  append_u64(out, static_cast<std::uint64_t>(meta.codec_opts.bitcomp_algorithm));
  append_u64(out, static_cast<std::uint64_t>(meta.codec_opts.deflate_algorithm));
  append_u64(out, static_cast<std::uint64_t>(meta.codec_opts.gdeflate_algorithm));
  append_u32(out, static_cast<std::uint32_t>(meta.codec_opts.ans_scheme));
  append_u32(out, static_cast<std::uint32_t>(meta.codec_opts.checksum_mode));
  append_u32(out, static_cast<std::uint32_t>(meta.codec_opts.bitstream_mode));
  append_u32(
      out,
      static_cast<std::uint32_t>(meta.codec_opts.sort_before_hw_decompress));
  append_string_ref(out, backend_ref);
  append_u64(out, static_cast<std::uint64_t>(string_table.size()));

  for (std::size_t i = 0; i < meta.tensors.size(); ++i) {
    const auto& desc = meta.tensors[i];
    const auto& refs = descriptor_refs[i];

    append_u64(out, static_cast<std::uint64_t>(desc.tensor_index));
    append_string_ref(out, refs.name);
    append_string_ref(out, refs.layer_name);
    append_u32(out, static_cast<std::uint32_t>(desc.precision));
    append_u32(out, static_cast<std::uint32_t>(desc.layout.rank));
    append_i64(out, static_cast<std::int64_t>(desc.layout.storage_offset));
    append_u32(out, desc.layout.is_contiguous ? 1u : 0u);
    append_u32(out, 0);
    for (int axis = 0; axis < TensorLayout::kMaxRank; ++axis) {
      append_i64(out, static_cast<std::int64_t>(desc.layout.sizes[axis]));
    }
    for (int axis = 0; axis < TensorLayout::kMaxRank; ++axis) {
      append_i64(out, static_cast<std::int64_t>(desc.layout.strides[axis]));
    }
    append_u64(out, static_cast<std::uint64_t>(desc.source_storage_byte_offset));
    append_u64(out, static_cast<std::uint64_t>(desc.source_storage_byte_size));
    append_u32(out, static_cast<std::uint32_t>(desc.exp_storage_kind));
    append_u32(out, static_cast<std::uint32_t>(desc.exp_codec_backend));
    append_u32(out, static_cast<std::uint32_t>(desc.sm_storage_kind));
    append_u64(out, static_cast<std::uint64_t>(desc.exp_logical_bytes));
    append_u64(out, static_cast<std::uint64_t>(desc.exp_stored_bytes));
    append_u64(out, static_cast<std::uint64_t>(desc.exp_payload_offset));
    append_u64(
        out,
        static_cast<std::uint64_t>(
            desc.exp_low_level_subchunk_compressed_sizes.size()));
    for (const std::uint32_t size : desc.exp_low_level_subchunk_compressed_sizes) {
      append_u32(out, size);
    }
    append_u64(out, static_cast<std::uint64_t>(desc.sm_logical_bytes));
    append_u64(out, static_cast<std::uint64_t>(desc.sm_stored_bytes));
    append_u64(out, static_cast<std::uint64_t>(desc.sm_payload_offset));
  }

  out.insert(
      out.end(),
      reinterpret_cast<const std::uint8_t*>(string_table.data()),
      reinterpret_cast<const std::uint8_t*>(string_table.data() + string_table.size()));
  return out;
}

CompressionPackageMeta deserialize_compression_package_meta_binary_impl(
    const void* data,
    std::size_t size) {
  if (data == nullptr && size != 0) {
    common::throw_invalid("binary metadata input pointer is null while size > 0");
  }
  if (size < kMetaBinaryMagic.size() + 2 * sizeof(std::uint32_t)) {
    common::throw_invalid("binary metadata payload is too small");
  }

  const auto* begin = static_cast<const std::uint8_t*>(data);
  const auto* cursor = begin;
  const auto* end = begin + size;

  if (std::memcmp(cursor, kMetaBinaryMagic.data(), kMetaBinaryMagic.size()) != 0) {
    common::throw_invalid("binary metadata magic does not match tensor_cucomp format");
  }
  cursor += kMetaBinaryMagic.size();

  const auto format_version = read_u32(cursor, end);
  (void)read_u32(cursor, end);
  if (format_version != kMetaBinaryFormatVersion) {
    common::throw_invalid("binary metadata format version is unsupported");
  }

  CompressionPackageMeta meta;
  meta.version = static_cast<int>(read_u32(cursor, end));
  meta.payload_holes = (read_u32(cursor, end) != 0);
  meta.payload_alignment = static_cast<int>(read_u32(cursor, end));
  meta.original_packed_storage_bytes = static_cast<std::size_t>(read_u64(cursor, end));
  meta.tensor_count = static_cast<std::size_t>(read_u64(cursor, end));
  meta.exp_payload_bytes = static_cast<std::size_t>(read_u64(cursor, end));
  meta.sm_payload_bytes = static_cast<std::size_t>(read_u64(cursor, end));

  meta.codec_opts.algorithm = static_cast<CodecAlgorithm>(read_u32(cursor, end));
  meta.codec_opts.data_type = static_cast<DataType>(read_u32(cursor, end));
  meta.codec_opts.chunk_size = static_cast<std::size_t>(read_u64(cursor, end));
  meta.codec_opts.cascaded_internal_chunk_bytes =
      static_cast<std::size_t>(read_u64(cursor, end));
  meta.codec_opts.cascaded_rles = static_cast<std::size_t>(read_u64(cursor, end));
  meta.codec_opts.cascaded_deltas = static_cast<std::size_t>(read_u64(cursor, end));
  meta.codec_opts.cascaded_use_bp = static_cast<std::size_t>(read_u64(cursor, end));
  meta.codec_opts.bitcomp_algorithm = static_cast<int>(read_u64(cursor, end));
  meta.codec_opts.deflate_algorithm = static_cast<int>(read_u64(cursor, end));
  meta.codec_opts.gdeflate_algorithm = static_cast<int>(read_u64(cursor, end));
  meta.codec_opts.ans_scheme = static_cast<ANSCompressionType>(read_u32(cursor, end));
  meta.codec_opts.checksum_mode = static_cast<ChecksumPolicy>(read_u32(cursor, end));
  meta.codec_opts.bitstream_mode = static_cast<BitstreamKind>(read_u32(cursor, end));
  meta.codec_opts.sort_before_hw_decompress = static_cast<int>(read_u32(cursor, end));
  const StringRef backend_ref = read_string_ref(cursor, end);
  const std::size_t string_table_size =
      static_cast<std::size_t>(read_u64(cursor, end));

  std::vector<DescriptorStringRefs> descriptor_refs;
  descriptor_refs.reserve(meta.tensor_count);
  meta.tensors.reserve(meta.tensor_count);

  for (std::size_t i = 0; i < meta.tensor_count; ++i) {
    TensorPartDescriptor desc;
    desc.tensor_index = static_cast<std::size_t>(read_u64(cursor, end));
    const StringRef name_ref = read_string_ref(cursor, end);
    const StringRef layer_name_ref = read_string_ref(cursor, end);
    desc.precision = static_cast<TensorPrecision>(read_u32(cursor, end));
    desc.layout.rank = static_cast<int>(read_u32(cursor, end));
    desc.layout.storage_offset = read_i64(cursor, end);
    desc.layout.is_contiguous = (read_u32(cursor, end) != 0);
    (void)read_u32(cursor, end);
    for (int axis = 0; axis < TensorLayout::kMaxRank; ++axis) {
      desc.layout.sizes[axis] = read_i64(cursor, end);
    }
    for (int axis = 0; axis < TensorLayout::kMaxRank; ++axis) {
      desc.layout.strides[axis] = read_i64(cursor, end);
    }
    desc.source_storage_byte_offset = static_cast<std::size_t>(read_u64(cursor, end));
    desc.source_storage_byte_size = static_cast<std::size_t>(read_u64(cursor, end));
    desc.exp_storage_kind = static_cast<StoredPartKind>(read_u32(cursor, end));
    desc.exp_codec_backend = static_cast<BatchedCodecBackend>(read_u32(cursor, end));
    desc.sm_storage_kind = static_cast<StoredPartKind>(read_u32(cursor, end));
    desc.exp_logical_bytes = static_cast<std::size_t>(read_u64(cursor, end));
    desc.exp_stored_bytes = static_cast<std::size_t>(read_u64(cursor, end));
    desc.exp_payload_offset = static_cast<std::size_t>(read_u64(cursor, end));
    const std::size_t low_level_size_count =
        static_cast<std::size_t>(read_u64(cursor, end));
    if (low_level_size_count >
        static_cast<std::size_t>(end - cursor) / sizeof(std::uint32_t)) {
      common::throw_invalid("binary metadata low-level sub-chunk sizes are truncated");
    }
    desc.exp_low_level_subchunk_compressed_sizes.reserve(low_level_size_count);
    for (std::size_t n = 0; n < low_level_size_count; ++n) {
      desc.exp_low_level_subchunk_compressed_sizes.push_back(read_u32(cursor, end));
    }
    desc.sm_logical_bytes = static_cast<std::size_t>(read_u64(cursor, end));
    desc.sm_stored_bytes = static_cast<std::size_t>(read_u64(cursor, end));
    desc.sm_payload_offset = static_cast<std::size_t>(read_u64(cursor, end));
    meta.tensors.push_back(std::move(desc));
    descriptor_refs.push_back(DescriptorStringRefs{name_ref, layer_name_ref});
  }

  if (static_cast<std::size_t>(end - cursor) < string_table_size) {
    common::throw_invalid("binary metadata string table is truncated");
  }

  const auto* string_table_begin = cursor;
  for (std::size_t i = 0; i < meta.tensors.size(); ++i) {
    meta.tensors[i].name = read_string_from_table(
        string_table_begin,
        string_table_size,
        descriptor_refs[i].name,
        "descriptor.name");
    meta.tensors[i].layer_name = read_string_from_table(
        string_table_begin,
        string_table_size,
        descriptor_refs[i].layer_name,
        "descriptor.layer_name");
  }
  meta.codec_opts.decompress_backend = read_string_from_table(
      string_table_begin,
      string_table_size,
      backend_ref,
      "codec_opts.decompress_backend");

  cursor += string_table_size;
  if (cursor != end) {
    common::throw_invalid("binary metadata payload contains trailing bytes");
  }

  validate_compression_package_meta(meta);
  return meta;
}

} // namespace top::package

std::vector<std::uint8_t> serialize_compression_package_meta_binary(
    const CompressionPackageMeta& meta) {
  return top::package::serialize_compression_package_meta_binary_impl(meta);
}

CompressionPackageMeta deserialize_compression_package_meta_binary(
    const void* data,
    std::size_t size) {
  return top::package::deserialize_compression_package_meta_binary_impl(data, size);
}

} // namespace tensor_cucomp
