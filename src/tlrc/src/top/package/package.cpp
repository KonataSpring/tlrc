#include "top/planner/representation.h"
#include "top/package/package.h"

#include "top/planner/codec_options.h"
#include "top/planner/payload_layout.h"

#include <utility>

namespace tlrc::top::package {
namespace pl = tlrc::top::planner;
TlrPackageMeta metadata_header(const TlrPackageMeta& source) {
  TlrPackageMeta meta;
  meta.version = source.version;
  meta.compression_mode = source.compression_mode;
  meta.codec_opts = source.codec_opts;
  meta.original_packed_storage_bytes = source.original_packed_storage_bytes;
  meta.exp_payload_bytes = source.exp_payload_bytes;
  meta.sm_payload_bytes = source.sm_payload_bytes;
  meta.payload_holes = source.payload_holes;
  meta.payload_alignment = source.payload_alignment;
  return meta;
}
TlrPackageMeta build_representation_meta(
    const EncodeRequest& req, const pl::InternalSplitCompressPlan& plan) {
  TlrPackageMeta meta;
  meta.compression_mode = req.compression_mode;
  meta.codec_opts =
      req.compression_mode == CompressionMode::NONE ? CodecOptions{} : req.codec_opts;
  meta.codec_opts.data_type = DataType::CHAR;
  meta.tensor_count = req.tensors.size();
  const bool split = pl::uses_split(req.compression_mode);
  for (std::size_t i = 0; i < req.tensors.size(); ++i) {
    const auto& input = req.tensors[i];
    const auto& task = plan.tasks[i];
    TensorPartDescriptor d;
    d.name = input.name;
    d.layer_name = input.layer_name;
    d.tensor_index = input.tensor_index;
    d.precision = input.precision;
    d.layout = input.layout;
    d.source_storage_byte_offset = meta.original_packed_storage_bytes;
    d.source_storage_byte_size = input.storage_byte_size;
    meta.original_packed_storage_bytes = common::checked_add(
        meta.original_packed_storage_bytes, input.storage_byte_size, "original storage bytes");
    d.exp_logical_bytes =
        split ? task.exp_logical_bytes
              : pl::raw_part_bytes(input.precision, input.layout, input.storage_byte_size);
    d.sm_logical_bytes = split ? task.sm_logical_bytes : 0;
    d.exp_codec_backend = d.sm_codec_backend = req.scheduler_opts.batched_codec_backend;
    if (req.compression_mode == CompressionMode::DIRECT) {
      d.exp_codec_data_type = pl::direct_codec_data_type(req.codec_opts.algorithm, input.precision);
      d.direct_byte_fallback = pl::direct_byte_fallback(req.codec_opts.algorithm, input.precision);
    }
    d.exp_storage_kind = pl::compresses_part(req.compression_mode, PackagePayloadKind::EXP)
                             ? StoredPartKind::COMPRESSED
                             : StoredPartKind::RAW;
    d.sm_storage_kind = pl::compresses_part(req.compression_mode, PackagePayloadKind::SM)
                            ? StoredPartKind::COMPRESSED
                            : StoredPartKind::RAW;
    if (d.exp_storage_kind == StoredPartKind::RAW) {
      d.exp_stored_bytes = d.exp_logical_bytes;
      d.exp_payload_offset = meta.exp_payload_bytes;
      meta.exp_payload_bytes =
          common::checked_add(meta.exp_payload_bytes, d.exp_stored_bytes, "raw EXP bytes");
    }
    if (d.sm_storage_kind == StoredPartKind::RAW) {
      d.sm_stored_bytes = d.sm_logical_bytes;
      d.sm_payload_offset = meta.sm_payload_bytes;
      meta.sm_payload_bytes =
          common::checked_add(meta.sm_payload_bytes, d.sm_stored_bytes, "raw SM bytes");
    }
    meta.tensors.push_back(std::move(d));
  }

  return meta;
}
std::size_t finalize_representation_part(TlrPackageMeta& meta, PackagePayloadKind part) {
    std::size_t cursor = 0;
    for (auto& d : meta.tensors) {
      const auto bytes = part == PackagePayloadKind::EXP ? d.exp_stored_bytes : d.sm_stored_bytes;
      const auto aligned =
          bytes ? pl::align_up_payload_offset(cursor, 8, "compressed part offset") : cursor;
      meta.payload_holes |= aligned != cursor;
      (part == PackagePayloadKind::EXP ? d.exp_payload_offset : d.sm_payload_offset) = aligned;
      cursor = common::checked_add(aligned, bytes, "final compressed part bytes");
    }
    meta.payload_alignment = 8;
    if (part == PackagePayloadKind::EXP) {
      meta.exp_payload_bytes = cursor;
    } else {
      meta.sm_payload_bytes = cursor;
    }

  return cursor;
}
}
