#pragma once
#include "tlrc/tlrc.h"
#include <vector>
namespace tlrc::top {
// Pointers borrow immutable metadata; callers must retain it while using them.
struct SelectionMatchSummary {
  std::vector<const TensorPartDescriptor*> selected_descs;
  std::size_t compact_output_bytes = 0;
};
void validate_decompress_selection(const DecompressSelection& sel);
SelectionMatchSummary collect_selected_descriptors(
    const TlrPackageMeta& meta, const DecompressSelection& sel);
}
