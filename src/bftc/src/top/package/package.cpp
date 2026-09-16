#include "top/package/package.h"

#include "top/planner/codec_options.h"
#include "top/planner/payload_layout.h"

#include <utility>

namespace bftc {

namespace top::package {

CompressionPackageMeta build_package_meta_from_plan(
    const CodecOptions& codec_opts,
    const top::planner::InternalSplitCompressPlan& plan,
    std::size_t original_packed_storage_bytes,
    const top::planner::ExpPayloadLayout& exp_layout,
    const std::vector<std::size_t>& sm_payload_offsets,
    std::size_t exp_payload_bytes,
    std::size_t sm_payload_bytes) {
  CompressionPackageMeta meta;
  meta.version = kCompressionPackageVersion;
  meta.codec_opts = top::planner::codec_opts_for_exp_part(codec_opts);
  meta.original_packed_storage_bytes = original_packed_storage_bytes;
  meta.tensor_count = plan.tasks.size();
  meta.exp_payload_bytes = exp_payload_bytes;
  meta.sm_payload_bytes = sm_payload_bytes;
  meta.payload_holes = exp_layout.payload_holes;
  meta.payload_alignment = exp_layout.payload_alignment;
  meta.tensors.reserve(plan.tasks.size());

  std::size_t source_offset = 0;

  for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
    const auto& task = plan.tasks[i];
    TensorPartDescriptor desc;
    desc.tensor_index = task.info.tensor_index;
    desc.name = task.info.name;
    desc.layer_name = task.info.layer_name;
    desc.precision = task.info.precision;
    desc.layout = task.info.layout;

    desc.source_storage_byte_offset = source_offset;
    desc.source_storage_byte_size = top::planner::canonical_storage_byte_size(task.info);

    desc.exp_storage_kind = StoredPartKind::COMPRESSED;
    desc.exp_codec_backend = task.exp_codec_backend;
    desc.exp_logical_bytes = task.exp_logical_bytes;
    desc.exp_stored_bytes = task.exp_compressed.compressed_bytes;
    desc.exp_payload_offset = exp_layout.offsets.at(i);
    desc.exp_low_level_subchunk_compressed_sizes =
        task.exp_compressed.low_level_subchunk_compressed_sizes;

    desc.sm_storage_kind = StoredPartKind::RAW;
    desc.sm_logical_bytes = task.sm_logical_bytes;
    desc.sm_stored_bytes = task.sm_logical_bytes;
    desc.sm_payload_offset = sm_payload_offsets.at(i);

    source_offset = common::checked_add(
        source_offset,
        desc.source_storage_byte_size,
        "aggregate virtual source payload bytes");

    meta.tensors.push_back(std::move(desc));
  }

  return meta;
}

} // namespace top::package

} // namespace bftc
