#include "top/planner/decompress_plan.h"
#include "top/selection.h"
#include "common/memory.h"
#include <algorithm>
#include <list>
#include <limits>
#include <mutex>
#include <unordered_map>
namespace bftc::top::planner {
namespace {
constexpr std::size_t kPreparedDecompressPlanCacheMinCapacity = 16;
constexpr std::size_t kPreparedDecompressPlanCacheMaxCapacity = 128;
constexpr std::size_t kPreparedDecompressPlanCacheTensorsPerEntry = 8;

struct PreparedDecompressPlanCacheKey {
  const CompressionPackageMeta* meta_ptr = nullptr;
  const TensorPartDescriptor* tensors_ptr = nullptr;
  std::size_t tensor_count = 0;
  std::size_t exp_payload_bytes = 0;
  std::size_t sm_payload_bytes = 0;
  std::size_t original_packed_storage_bytes = 0;
  // Content fingerprint over all descriptor offsets/sizes. Metas are often
  // short-lived stack/heap objects whose addresses get reused across calls;
  // without this, two different metas with equal aggregate sizes could alias
  // one cache entry and decompress with the wrong per-tensor offsets.
  std::uint64_t descs_fingerprint = 0;
  int version = 0;
  int decompress_all = 0;
  std::vector<std::string> tensor_names;
  std::vector<std::string> layer_names;
  std::vector<std::size_t> tensor_indices;

  bool operator==(const PreparedDecompressPlanCacheKey& other) const {
    return meta_ptr == other.meta_ptr &&
           tensors_ptr == other.tensors_ptr &&
           tensor_count == other.tensor_count &&
           exp_payload_bytes == other.exp_payload_bytes &&
           sm_payload_bytes == other.sm_payload_bytes &&
           original_packed_storage_bytes == other.original_packed_storage_bytes &&
           descs_fingerprint == other.descs_fingerprint &&
           version == other.version &&
           decompress_all == other.decompress_all &&
           tensor_names == other.tensor_names &&
           layer_names == other.layer_names &&
           tensor_indices == other.tensor_indices;
  }
};

std::uint64_t fingerprint_meta_descriptors(const CompressionPackageMeta& meta) {
  std::uint64_t fp = 1469598103934665603ull;  // FNV-1a offset basis
  const auto mix = [&fp](std::uint64_t value) {
    fp ^= value;
    fp *= 1099511628211ull;  // FNV-1a prime
  };
  mix(static_cast<std::uint64_t>(meta.compression_mode));
  for (const auto& t : meta.tensors) {
    mix(static_cast<std::uint64_t>(t.exp_codec_data_type));
    mix(static_cast<std::uint64_t>(t.exp_storage_kind));
    mix(static_cast<std::uint64_t>(t.exp_codec_backend));
    mix(static_cast<std::uint64_t>(t.sm_storage_kind));
    mix(static_cast<std::uint64_t>(t.sm_codec_backend));
    mix(static_cast<std::uint64_t>(t.sm_logical_bytes));
    mix(static_cast<std::uint64_t>(t.direct_byte_fallback));
    mix(static_cast<std::uint64_t>(t.sm_low_level_subchunk_compressed_sizes.size()));
    for (auto size : t.sm_low_level_subchunk_compressed_sizes) mix(size);
    mix(static_cast<std::uint64_t>(t.tensor_index));
    mix(static_cast<std::uint64_t>(t.exp_payload_offset));
    mix(static_cast<std::uint64_t>(t.exp_stored_bytes));
    mix(static_cast<std::uint64_t>(t.exp_logical_bytes));
    mix(static_cast<std::uint64_t>(t.sm_payload_offset));
    mix(static_cast<std::uint64_t>(t.sm_stored_bytes));
    mix(static_cast<std::uint64_t>(t.source_storage_byte_offset));
    mix(static_cast<std::uint64_t>(t.source_storage_byte_size));
    mix(static_cast<std::uint64_t>(t.precision));
    mix(static_cast<std::uint64_t>(t.layout.rank));
    mix(static_cast<std::uint64_t>(t.layout.storage_offset));
    mix(static_cast<std::uint64_t>(t.layout.is_contiguous));
    for (int axis = 0; axis < t.layout.rank; ++axis) {
      mix(static_cast<std::uint64_t>(t.layout.sizes[axis]));
      mix(static_cast<std::uint64_t>(t.layout.strides[axis]));
    }
    mix(static_cast<std::uint64_t>(t.layout.numel()));
    mix(static_cast<std::uint64_t>(t.exp_low_level_subchunk_compressed_sizes.size()));
    for (const std::uint32_t size : t.exp_low_level_subchunk_compressed_sizes) {
      mix(static_cast<std::uint64_t>(size));
    }
  }
  return fp;
}

struct PreparedDecompressPlanCacheEntry {
  PreparedDecompressPlanCacheKey key;
  std::shared_ptr<const top::planner::PreparedDecompressPlanTemplate> plan;
};

struct PreparedDecompressPlanCache {
  std::mutex mu;
  std::list<PreparedDecompressPlanCacheEntry> lru_entries;
  std::size_t adaptive_capacity = kPreparedDecompressPlanCacheMinCapacity;
};

PreparedDecompressPlanCache& prepared_decompress_plan_cache() {
  static PreparedDecompressPlanCache cache;
  return cache;
}

PreparedDecompressPlanCacheKey make_prepared_decompress_plan_cache_key(
    const CompressionPackageMeta& meta,
    const DecompressSelection& selection) {
  PreparedDecompressPlanCacheKey key;
  key.meta_ptr = &meta;
  key.tensors_ptr = meta.tensors.data();
  key.tensor_count = meta.tensor_count;
  key.exp_payload_bytes = meta.exp_payload_bytes;
  key.sm_payload_bytes = meta.sm_payload_bytes;
  key.original_packed_storage_bytes = meta.original_packed_storage_bytes;
  key.descs_fingerprint = fingerprint_meta_descriptors(meta);
  key.version = meta.version;
  key.decompress_all = selection.decompress_all;
  key.tensor_names = selection.tensor_names;
  key.layer_names = selection.layer_names;
  key.tensor_indices = selection.tensor_indices;
  return key;
}

std::size_t next_power_of_two_at_least(std::size_t value) {
  if (value <= 1) {
    return 1;
  }
  std::size_t out = 1;
  while (out < value && out <= (std::numeric_limits<std::size_t>::max() / 2)) {
    out *= 2;
  }
  return out;
}

std::size_t adaptive_prepared_decompress_plan_cache_capacity(
    const CompressionPackageMeta& meta) {
  const std::size_t suggested =
      next_power_of_two_at_least(
          std::max<std::size_t>(
              1,
              (meta.tensor_count + kPreparedDecompressPlanCacheTensorsPerEntry - 1) /
                  kPreparedDecompressPlanCacheTensorsPerEntry));
  return std::clamp(
      suggested,
      kPreparedDecompressPlanCacheMinCapacity,
      kPreparedDecompressPlanCacheMaxCapacity);
}

std::shared_ptr<const top::planner::PreparedDecompressPlanTemplate>
build_prepared_decompress_plan_template(
    const CompressionPackageMeta& meta,
    const DecompressSelection& selection) {
  const auto selection_summary = top::collect_selected_descriptors(meta, selection);

  auto plan = std::make_shared<top::planner::PreparedDecompressPlanTemplate>();
  plan->compact_output_bytes = selection_summary.compact_output_bytes;
  plan->tasks.reserve(selection_summary.selected_descs.size());

  std::size_t compact_offset = 0;
  for (const auto* desc : selection_summary.selected_descs) {
    top::planner::PreparedDecompressTaskTemplate task;
    task.desc = *desc;
    task.compact_output_byte_offset = compact_offset;
    plan->tasks.push_back(std::move(task));
    compact_offset = common::checked_add(
        compact_offset,
        desc->source_storage_byte_size,
        "prepared decompress compact output bytes");
  }

  return plan;
}

const TensorOutputView* find_output_view_for_tensor_index(
    const std::unordered_map<std::size_t, const TensorOutputView*>& outputs_by_index,
    std::size_t tensor_index) {
  const auto it = outputs_by_index.find(tensor_index);
  return (it == outputs_by_index.end()) ? nullptr : it->second;
}

bool outputs_match_prepared_order(
    const std::vector<TensorOutputView>& outputs,
    const top::planner::PreparedDecompressPlanTemplate& prepared) {
  if (outputs.size() != prepared.tasks.size()) {
    return false;
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    if (outputs[i].tensor_index != prepared.tasks[i].desc.tensor_index) {
      return false;
    }
  }
  return true;
}


}
PreparedDecompressPlanHandle get_prepared_decompress_plan(
    const CompressionPackageMeta& meta,
    const DecompressSelection& selection,
    bool collect_metrics) {
  const auto t0 = collect_metrics
                      ? std::chrono::steady_clock::now()
                      : std::chrono::steady_clock::time_point{};
  const auto key = make_prepared_decompress_plan_cache_key(meta, selection);
  auto& cache = prepared_decompress_plan_cache();

  {
    std::lock_guard<std::mutex> lock(cache.mu);
    for (auto it = cache.lru_entries.begin(); it != cache.lru_entries.end(); ++it) {
      if (!(it->key == key)) {
        continue;
      }

      PreparedDecompressPlanHandle handle;
      handle.plan = it->plan;
      cache.lru_entries.splice(cache.lru_entries.begin(), cache.lru_entries, it);
      if (collect_metrics) {
        const auto t1 = std::chrono::steady_clock::now();
        handle.selection_ms = common::wall_elapsed_ms(t0, t1);
      }
      return handle;
    }
  }

  auto prepared = build_prepared_decompress_plan_template(meta, selection);

  {
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.adaptive_capacity =
        std::max(cache.adaptive_capacity, adaptive_prepared_decompress_plan_cache_capacity(meta));
    cache.lru_entries.push_front(PreparedDecompressPlanCacheEntry{
        std::move(key),
        prepared});
    while (cache.lru_entries.size() > cache.adaptive_capacity) {
      cache.lru_entries.pop_back();
    }
  }

  PreparedDecompressPlanHandle handle;
  handle.plan = std::move(prepared);
  if (collect_metrics) {
    const auto t1 = std::chrono::steady_clock::now();
    handle.selection_ms = common::wall_elapsed_ms(t0, t1);
  }
  return handle;
}

top::planner::InternalDecompressMergePlan make_decompress_into_plan(
    const DecompressIntoTensorViewsRequest& req,
    bool collect_metrics) {
  top::planner::InternalDecompressMergePlan plan;
  auto prepared = get_prepared_decompress_plan(
      req.package.meta,
      req.selection,
      collect_metrics);
  const auto plan_t0 = collect_metrics
                           ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
  plan.prepared_template = prepared.plan;
  plan.selection_ms = prepared.selection_ms;
  plan.compact_output_bytes = prepared.plan->compact_output_bytes;
  plan.tasks.reserve(prepared.plan->tasks.size());

  std::unordered_map<std::size_t, const TensorOutputView*> outputs_by_index;
  const bool ordered_outputs =
      outputs_match_prepared_order(req.outputs, *prepared.plan);
  if (!ordered_outputs) {
    outputs_by_index.reserve(req.outputs.size());
    for (const auto& output : req.outputs) {
      outputs_by_index.emplace(output.tensor_index, &output);
    }
  }

  for (std::size_t i = 0; i < prepared.plan->tasks.size(); ++i) {
    const auto& prepared_task = prepared.plan->tasks[i];
    const auto& desc = prepared_task.desc;
    const TensorOutputView* output_ptr = nullptr;
    if (ordered_outputs) {
      output_ptr = &req.outputs[i];
    } else {
      output_ptr =
          find_output_view_for_tensor_index(outputs_by_index, desc.tensor_index);
    }
    if (output_ptr == nullptr) {
      common::throw_invalid(
          "missing output tensor for tensor_index " +
          std::to_string(desc.tensor_index));
    }

    const auto& output = *output_ptr;
    top::planner::TensorTask task;
    task.info.name = output.name.empty() ? desc.name : output.name;
    task.info.tensor_index = output.tensor_index;
    task.info.layer_name =
        output.layer_name.empty() ? desc.layer_name : output.layer_name;
    task.info.precision = output.precision;
    task.info.layout = output.layout;
    task.info.storage_byte_offset = 0;
    task.info.storage_byte_size = output.storage_byte_size;
    task.packed_output_base =
        (output.storage_byte_size == 0) ? nullptr : static_cast<uint8_t*>(output.ptr);
    task.package_desc = &prepared_task.desc;
    task.original_storage_byte_offset = desc.source_storage_byte_offset;
    task.compact_output_byte_offset = prepared_task.compact_output_byte_offset;
    task.exp_logical_bytes = desc.exp_logical_bytes;
    task.sm_logical_bytes = desc.sm_logical_bytes;
    plan.tasks.push_back(std::move(task));
  }

  if (collect_metrics) {
    const auto plan_t1 = std::chrono::steady_clock::now();
    plan.plan_ms = common::wall_elapsed_ms(plan_t0, plan_t1);
  }
  return plan;
}

}
