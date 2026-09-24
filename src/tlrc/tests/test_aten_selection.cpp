#include "tlrc/aten.h"
#include <iostream>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void rejects(const tlrc::AtenDecodeRequest& request) {
  bool failed = false;
  try { tlrc::decode(request); }
  catch (const std::invalid_argument&) { failed = true; }
  check(failed, "ATen selection must use the core rejection rules");
}
}

int main() {
  try {
    std::vector<tlrc::AtenTensorEntry> inputs{
        {"a", at::arange(33, at::TensorOptions().dtype(at::kFloat)), "shared", 17},
        {"b", at::arange(19, at::TensorOptions().dtype(at::kHalf)), "other", 4},
        {"c", at::arange(7, at::TensorOptions().dtype(at::kBFloat16)), "shared", 29}};
    auto encoded = tlrc::encode(inputs);
    tlrc::TlrPackageOwner owner(std::move(encoded.package));
    tlrc::AtenDecodeRequest request;
    request.package = owner.get();
    request.selection.decompress_all = 0;
    request.selection.tensor_names = {"b"};
    request.selection.layer_names = {"shared"};
    request.selection.tensor_indices = {29};
    const auto all = tlrc::decode(request);
    check(all.entries.size() == 3, "selection union must deduplicate matches");
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      check(all.entries[i].tensor_index == inputs[i].tensor_index, "selection preserves metadata order");
      check(at::equal(all.entries[i].tensor.cpu().view(at::kByte), inputs[i].tensor.view(at::kByte)),
            "selected tensor bits differ");
    }
    request.selection.tensor_names.clear();
    request.selection.layer_names.clear();
    request.selection.tensor_indices = {29, 17};
    request.outputs = {all.entries[2], all.entries[0]};
    auto reused = tlrc::decode(request);
    check(reused.entries.size() == 2 && reused.entries[0].tensor_index == 17 &&
          reused.entries[1].tensor_index == 29, "nonconsecutive selection follows metadata order");
    check(reused.entries[0].tensor.data_ptr() == all.entries[0].tensor.data_ptr() &&
          reused.entries[1].tensor.data_ptr() == all.entries[2].tensor.data_ptr(), "reordered output reuse");
    request.outputs.clear();
    request.selection.tensor_names = {"missing"};
    rejects(request);
    request.selection = {};
    request.selection.decompress_all = 2;
    rejects(request);
    request.selection.decompress_all = 0;
    rejects(request);
    request.selection.decompress_all = 1;
    request.selection.tensor_names = {"a"};
    rejects(request);
    request.selection = {};
    request.package.meta.tensors[0].layout.rank = tlrc::TensorLayout::kMaxRank + 1;
    rejects(request);
    tlrc::AtenEncodeRequest segmented_request;
    segmented_request.tensors = inputs;
    segmented_request.output_location = tlrc::MemoryLocation::HOST;
    segmented_request.destination_allocator = [](const tlrc::TlrPackageMeta& meta) {
      tlrc::PayloadDestinations destinations;
      auto section = [](std::size_t bytes) {
        auto storage = std::make_shared<std::vector<std::uint8_t>>(bytes);
        tlrc::PayloadSegment segment;
        segment.buffer.ptr = storage->data();
        segment.buffer.bytes = storage->size();
        segment.buffer.ownership = tlrc::BufferOwnership::EXTERNAL;
        segment.buffer.owner = storage;
        return std::vector<tlrc::PayloadSegment>{std::move(segment)};
      };
      destinations.exp_segments = section(meta.exp_payload_bytes);
      destinations.sm_segments = section(meta.sm_payload_bytes);
      return destinations;
    };
    auto segmented = tlrc::encode(segmented_request);
    tlrc::TlrPackageOwner segmented_owner(std::move(segmented.package));
    const auto restored = tlrc::decode(segmented_owner.get());
    check(restored.entries.size() == inputs.size(), "ATen segmented output count");
    for (std::size_t i = 0; i < inputs.size(); ++i)
      check(at::equal(restored.entries[i].tensor.cpu().view(at::kByte), inputs[i].tensor.view(at::kByte)),
            "ATen segmented package bits differ");
    std::cout << "ATen shared selection, rejection and output reuse passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
