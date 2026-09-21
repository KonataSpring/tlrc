#include "bftc/aten.h"
#include <iostream>
#include <stdexcept>

int main() {
  try {
    auto base = at::arange(8, at::TensorOptions().dtype(at::kBFloat16));
    auto scalar = base.select(0, 3);
    bftc::AtenSplitCompressRequest compression;
    compression.tensors.push_back({"scale", scalar, "layer", 17,
        reinterpret_cast<std::uintptr_t>(base.data_ptr())});
    compression.compression_mode = bftc::CompressionMode::BOTH;
    auto encoded = bftc::tensors_split_compress(compression);
    bftc::CompressionPackageOwner package(std::move(encoded.package));
    if (package->meta.tensors[0].layout.rank != 0)
      throw std::runtime_error("ATen scalar metadata lost rank");
    bftc::AtenDecompressMergeRequest restore;
    restore.package = package.get();
    auto result = bftc::tensors_decompress_merge(restore);
    const auto& actual = result.entries.at(0).tensor;
    if (actual.dim() != 0 || actual.storage_offset() != 3 ||
        !at::equal(actual.reshape({1}).view(at::kByte).cpu(),
                   scalar.reshape({1}).view(at::kByte)))
      throw std::runtime_error("ATen scalar round-trip mismatch");
    auto output_base = at::empty({8}, actual.options());
    auto output = output_base.select(0, 3);
    restore.outputs.push_back({"scale", output, "layer", 17,
        reinterpret_cast<std::uintptr_t>(output_base.data_ptr())});
    auto reused = bftc::tensors_decompress_merge(restore);
    if (reused.entries[0].tensor.data_ptr() != output.data_ptr() ||
        !at::equal(output.reshape({1}).view(at::kByte).cpu(),
                   scalar.reshape({1}).view(at::kByte)))
      throw std::runtime_error("ATen scalar output reuse mismatch");
    std::cout << "ATen scalar round-trip passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
