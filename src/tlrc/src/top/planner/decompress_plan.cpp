#include "top/planner/decompress_plan.h"
#include "top/selection.h"
#include "common/memory.h"
#include <algorithm>
#include <list>
#include <mutex>
#include <tuple>
#include <unordered_map>
namespace tlrc::top::planner {
namespace {
constexpr std::size_t kPreparedDecompressPlanCacheMaxEntries = 128;
constexpr std::size_t kPreparedDecompressPlanCacheMaxBytes = 8 * 1024 * 1024;

// One field inventory drives hashing, exact comparison and snapshot construction.
// Identity belongs to the current request; only active layout axes are structural.
template <typename Descriptor>
auto descriptor_fields(Descriptor& d) {
  return std::tie(d.precision, d.layout.rank, d.layout.storage_offset,
      d.layout.is_contiguous, d.source_storage_byte_offset, d.source_storage_byte_size,
      d.exp_storage_kind, d.exp_codec_backend, d.exp_codec_data_type, d.direct_byte_fallback,
      d.exp_logical_bytes, d.exp_stored_bytes, d.exp_payload_offset,
      d.sm_storage_kind, d.sm_codec_backend, d.sm_logical_bytes, d.sm_stored_bytes,
      d.sm_payload_offset);
}

bool same_structure(const TensorPartDescriptor& a, const TensorPartDescriptor& b) {
  if (descriptor_fields(a) != descriptor_fields(b) ||
      a.exp_low_level_subchunk_compressed_sizes != b.exp_low_level_subchunk_compressed_sizes ||
      a.sm_low_level_subchunk_compressed_sizes != b.sm_low_level_subchunk_compressed_sizes)
    return false;
  for (int axis = 0; axis < a.layout.rank; ++axis)
    if (a.layout.sizes[axis] != b.layout.sizes[axis] ||
        a.layout.strides[axis] != b.layout.strides[axis]) return false;
  return true;
}

std::uint64_t fingerprint_selected_structure(
    const std::vector<const TensorPartDescriptor*>& descriptors) {
  std::uint64_t fp = 14695981039346656037ull;
  const auto mix = [&fp](auto value) {
    fp ^= static_cast<std::uint64_t>(value);
    fp *= 1099511628211ull;
  };
  mix(descriptors.size());
  for (const auto* desc : descriptors) {
    std::apply([&mix](const auto&... fields) { (mix(fields), ...); }, descriptor_fields(*desc));
    for (int axis = 0; axis < desc->layout.rank; ++axis) {
      mix(desc->layout.sizes[axis]);
      mix(desc->layout.strides[axis]);
    }
    for (const auto* sizes : {&desc->exp_low_level_subchunk_compressed_sizes,
                              &desc->sm_low_level_subchunk_compressed_sizes}) {
      mix(sizes->size());
      for (auto bytes : *sizes) mix(bytes);
    }
  }
  return fp;
}

bool matches_selected_structure(const PreparedDecompressPlanTemplate& plan,
    const std::vector<const TensorPartDescriptor*>& descriptors) {
  if (plan.tasks.size() != descriptors.size()) return false;
  for (std::size_t i = 0; i < descriptors.size(); ++i)
    if (!same_structure(plan.tasks[i].desc, *descriptors[i])) return false;
  return true;
}

struct PreparedDecompressPlanCacheEntry {
  std::uint64_t fingerprint = 0;
  std::shared_ptr<const PreparedDecompressPlanTemplate> plan;
  std::size_t bytes = 0;
};
struct PreparedDecompressPlanCache {
  std::mutex mu;
  std::list<PreparedDecompressPlanCacheEntry> lru_entries;
  std::size_t bytes = 0;
};
PreparedDecompressPlanCache& prepared_decompress_plan_cache() {
  static PreparedDecompressPlanCache cache;
  return cache;
}

std::shared_ptr<const PreparedDecompressPlanTemplate> find_prepared_plan(
    PreparedDecompressPlanCache& cache, std::uint64_t fingerprint,
    const std::vector<const TensorPartDescriptor*>& descriptors) {
  // Caller holds the mutex. A hash match alone never establishes equivalence.
  for (auto it = cache.lru_entries.begin(); it != cache.lru_entries.end(); ++it) {
    if (it->fingerprint != fingerprint || !matches_selected_structure(*it->plan, descriptors))
      continue;
    auto plan = it->plan;
    cache.lru_entries.splice(cache.lru_entries.begin(), cache.lru_entries, it);
    return plan;
  }
  return {};
}

std::shared_ptr<const PreparedDecompressPlanTemplate> build_prepared_plan(
    const top::SelectionMatchSummary& selection) {
  auto plan = std::make_shared<PreparedDecompressPlanTemplate>();
  plan->compact_output_bytes = selection.compact_output_bytes;
  plan->tasks.reserve(selection.selected_descs.size());
  std::size_t offset = 0;
  for (const auto* desc : selection.selected_descs) {
    PreparedDecompressTaskTemplate task;
    descriptor_fields(task.desc) = descriptor_fields(*desc);
    std::copy_n(desc->layout.sizes.begin(), desc->layout.rank, task.desc.layout.sizes.begin());
    std::copy_n(desc->layout.strides.begin(), desc->layout.rank, task.desc.layout.strides.begin());
    task.desc.exp_low_level_subchunk_compressed_sizes = desc->exp_low_level_subchunk_compressed_sizes;
    task.desc.sm_low_level_subchunk_compressed_sizes = desc->sm_low_level_subchunk_compressed_sizes;
    task.compact_output_byte_offset = offset;
    offset = common::checked_add(offset, desc->source_storage_byte_size,
                                 "prepared decompress compact output bytes");
    plan->tasks.push_back(std::move(task));
  }
  return plan;
}

std::size_t prepared_plan_bytes(const PreparedDecompressPlanTemplate& plan) {
  auto bytes = common::checked_add(sizeof(PreparedDecompressPlanTemplate),
      common::checked_mul(plan.tasks.capacity(), sizeof(PreparedDecompressTaskTemplate),
                          "prepared template tasks"), "prepared template bytes");
  for (const auto& task : plan.tasks)
    for (const auto* sizes : {&task.desc.exp_low_level_subchunk_compressed_sizes,
                              &task.desc.sm_low_level_subchunk_compressed_sizes})
      bytes = common::checked_add(bytes,
          common::checked_mul(sizes->capacity(), sizeof(std::uint32_t), "prepared template sidecar"),
          "prepared template bytes");
  return bytes;
}

const TensorOutputView* find_output_view_for_tensor_index(
    const std::unordered_map<std::size_t, const TensorOutputView*>& outputs_by_index,
    std::size_t tensor_index) {
  const auto it = outputs_by_index.find(tensor_index);
  return (it == outputs_by_index.end()) ? nullptr : it->second;
}

bool outputs_match_prepared_order(const std::vector<TensorOutputView>& outputs,
    const std::vector<const TensorPartDescriptor*>& descriptors) {
  if (outputs.size() != descriptors.size()) return false;
  for (std::size_t i = 0; i < outputs.size(); ++i)
    if (outputs[i].tensor_index != descriptors[i]->tensor_index) return false;
  return true;
}
} // namespace

PreparedDecompressPlanHandle get_prepared_decompress_plan(
    const TlrPackageMeta& meta, const DecompressSelection& selection, bool collect_metrics) {
  const auto t0 = collect_metrics ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
  // Resolve against the current metadata on every call, including cache hits.
  // This also rejects stale/unmatched names before consulting structural entries.
  auto selected = top::collect_selected_descriptors(meta, selection);
  const auto fingerprint = fingerprint_selected_structure(selected.selected_descs);
  auto& cache = prepared_decompress_plan_cache();
  PreparedDecompressPlanHandle handle;
  {
    std::lock_guard<std::mutex> lock(cache.mu);
    handle.plan = find_prepared_plan(cache, fingerprint, selected.selected_descs);
  }
  if (!handle.plan) {
    auto candidate = build_prepared_plan(selected);
    const auto bytes = prepared_plan_bytes(*candidate);
    std::lock_guard<std::mutex> lock(cache.mu);
    // Another thread may have populated the same structure during construction.
    handle.plan = find_prepared_plan(cache, fingerprint, selected.selected_descs);
    if (!handle.plan) {
      handle.plan = std::move(candidate);
      if (bytes <= kPreparedDecompressPlanCacheMaxBytes) {
        while (!cache.lru_entries.empty() &&
            (cache.lru_entries.size() >= kPreparedDecompressPlanCacheMaxEntries ||
             cache.bytes > kPreparedDecompressPlanCacheMaxBytes - bytes)) {
          cache.bytes -= cache.lru_entries.back().bytes;
          cache.lru_entries.pop_back();
        }
        cache.lru_entries.push_front({fingerprint, handle.plan, bytes});
        cache.bytes += bytes;
      }
    }
  }
  handle.selected_descs = std::move(selected.selected_descs);
  if (collect_metrics) handle.selection_ms = common::wall_elapsed_ms(t0, std::chrono::steady_clock::now());
  return handle;
}

top::planner::InternalDecompressMergePlan make_decompress_into_plan(
    const DecodeRequest& req,
    PreparedDecompressPlanHandle prepared,
    bool collect_metrics) {
  top::planner::InternalDecompressMergePlan plan;
  const auto plan_t0 = collect_metrics
                           ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
  plan.selection_ms = prepared.selection_ms;
  plan.compact_output_bytes = prepared.plan->compact_output_bytes;
  plan.tasks.reserve(prepared.plan->tasks.size());

  std::unordered_map<std::size_t, const TensorOutputView*> outputs_by_index;
  const bool ordered_outputs =
      outputs_match_prepared_order(req.outputs, prepared.selected_descs);
  if (!ordered_outputs) {
    outputs_by_index.reserve(req.outputs.size());
    for (const auto& output : req.outputs) {
      outputs_by_index.emplace(output.tensor_index, &output);
    }
  }

  for (std::size_t i = 0; i < prepared.plan->tasks.size(); ++i) {
    const auto& prepared_task = prepared.plan->tasks[i];
    const auto& desc = *prepared.selected_descs[i];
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
    task.output_index = static_cast<std::size_t>(output_ptr - req.outputs.data());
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
    task.package_desc = &desc;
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
