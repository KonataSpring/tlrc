#pragma once

#include <tlrc/tlrc.h>

#include <ATen/ATen.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tlrc {

struct AtenTensorEntry {
  std::string name;
  at::Tensor tensor;
  std::string layer_name;
  std::size_t tensor_index = 0;
  std::optional<std::uintptr_t> storage_base_ptr;
};

struct AtenEncodeRequest {
  std::vector<AtenTensorEntry> tensors;
  CompressionMode compression_mode = CompressionMode::EXP;
  MemoryLocation output_location = MemoryLocation::DEVICE;

  SplitMergeOptions split_merge_opts{};
  CodecOptions codec_opts{};
  PayloadSegmentAllocator destination_allocator;
  SchedulerOptions scheduler_opts{};
  ReportOptions report_opts{};
};

struct AtenEncodeResult {
  TlrPackage package;
  std::optional<LibraryRunReport> report;
};

struct AtenDecodeRequest {
  TlrPackage package;
  DecompressSelection selection{};
  std::vector<AtenTensorEntry> outputs;

  SplitMergeOptions split_merge_opts{};
  SchedulerOptions scheduler_opts{};
  ReportOptions report_opts{};
};

struct AtenDecodeResult {
  std::vector<AtenTensorEntry> entries;
  std::optional<LibraryRunReport> report;

  std::unordered_map<std::string, at::Tensor> to_dict(
      bool strict_unique_names = true) const {
    std::unordered_map<std::string, at::Tensor> output;
    output.reserve(entries.size());
    for (const auto& entry : entries) {
      if (strict_unique_names && output.find(entry.name) != output.end()) {
        throw std::invalid_argument(
            "AtenDecodeResult::to_dict encountered duplicate tensor name: " +
            entry.name);
      }
      output.emplace(entry.name, entry.tensor);
    }
    return output;
  }
};

AtenEncodeResult encode(const AtenEncodeRequest& req);

inline AtenEncodeResult encode(
    const std::vector<AtenTensorEntry>& tensors,
    MemoryLocation output_location = MemoryLocation::DEVICE,
    const SplitMergeOptions& split_merge_opts = SplitMergeOptions{},
    const CodecOptions& codec_opts = CodecOptions{},
    const SchedulerOptions& scheduler_opts = SchedulerOptions{},
    const ReportOptions& report_opts = ReportOptions{},
    CompressionMode compression_mode = CompressionMode::EXP) {
  AtenEncodeRequest req;
  req.tensors = tensors;
  req.compression_mode = compression_mode;
  req.output_location = output_location;
  req.split_merge_opts = split_merge_opts;
  req.codec_opts = codec_opts;
  req.scheduler_opts = scheduler_opts;
  req.report_opts = report_opts;
  return encode(req);
}

inline AtenEncodeResult encode(
    const std::unordered_map<std::string, at::Tensor>& tensors,
    MemoryLocation output_location = MemoryLocation::DEVICE,
    const SplitMergeOptions& split_merge_opts = SplitMergeOptions{},
    const CodecOptions& codec_opts = CodecOptions{},
    const SchedulerOptions& scheduler_opts = SchedulerOptions{},
    const ReportOptions& report_opts = ReportOptions{},
    CompressionMode compression_mode = CompressionMode::EXP) {
  std::vector<AtenTensorEntry> entries;
  entries.reserve(tensors.size());
  std::size_t tensor_index = 0;
  for (const auto& [name, tensor] : tensors) {
    AtenTensorEntry entry;
    entry.name = name;
    entry.tensor = tensor;
    entry.tensor_index = tensor_index++;
    entries.push_back(std::move(entry));
  }
  return encode(
      entries,
      output_location,
      split_merge_opts,
      codec_opts,
      scheduler_opts,
      report_opts,
      compression_mode);
}

AtenDecodeResult decode(const AtenDecodeRequest& req);

inline AtenDecodeResult decode(
    const TlrPackage& package,
    const DecompressSelection& selection = DecompressSelection{},
    const SplitMergeOptions& split_merge_opts = SplitMergeOptions{},
    const SchedulerOptions& scheduler_opts = SchedulerOptions{},
    const ReportOptions& report_opts = ReportOptions{}) {
  AtenDecodeRequest req;
  req.package = package;
  req.selection = selection;
  req.split_merge_opts = split_merge_opts;
  req.scheduler_opts = scheduler_opts;
  req.report_opts = report_opts;
  return decode(req);
}

inline AtenDecodeResult decode(
    const TlrPackage& package,
    const std::vector<AtenTensorEntry>& outputs,
    const DecompressSelection& selection,
    const SplitMergeOptions& split_merge_opts = SplitMergeOptions{},
    const SchedulerOptions& scheduler_opts = SchedulerOptions{},
    const ReportOptions& report_opts = ReportOptions{}) {
  AtenDecodeRequest req;
  req.package = package;
  req.selection = selection;
  req.outputs = outputs;
  req.split_merge_opts = split_merge_opts;
  req.scheduler_opts = scheduler_opts;
  req.report_opts = report_opts;
  return decode(req);
}

} // namespace tlrc
