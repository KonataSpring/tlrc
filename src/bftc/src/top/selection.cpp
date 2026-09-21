#include "top/selection.h"
#include "common/common_internal.h"
#include <unordered_set>
namespace bftc::top {
namespace {
inline bool selection_requests_all(const DecompressSelection& sel) {
  return sel.decompress_all != 0;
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

SelectionMatchSummary collect_selected_descriptors(
    const CompressionPackageMeta& meta,
    const DecompressSelection& sel) {
  SelectionMatchSummary out;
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

}
