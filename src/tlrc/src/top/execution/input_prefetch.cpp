#include "top/execution/input_prefetch.h"
#include "top/execution/pinned_windows.h"
#include "common/memory.h"
#include "common/host_memory.h"
#include "top/planner/input_staging_layout.h"
#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace tlrc::top::execution {
StagedInputs::Allocation::Allocation(std::size_t bytes, cudaStream_t stream, bool workspace_reuse,
                                    std::size_t max_bytes) {
  if (workspace_reuse) {
    int device = 0;
    common::check_cuda(cudaGetDevice(&device), "query input-slot device");
    buffer = common::DeviceBufferOwner::make_reusable_stream_allocation(bytes, device, stream, max_bytes);
  } else {
    buffer = common::DeviceBufferOwner(bytes, stream, true);
  }
  common::check_cuda(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming),
                     "create input-slot consumption event");
}
StagedInputs::Allocation::~Allocation() {
  if (consumed) cudaEventDestroy(consumed);
}
StagedInputs::~StagedInputs() = default;
std::size_t StagedInputs::physical_capacity() const {
  std::size_t capacity = 0;
  for (const auto& owner : owners)
    capacity = common::checked_add(capacity, owner->buffer.bytes, "resident input capacity");
  return capacity;
}
std::unique_ptr<StagedInputs> StagedInputs::take(const std::vector<std::size_t>& keys) {
  auto out = std::make_unique<StagedInputs>();
  const std::unordered_set<std::size_t> selected_keys(keys.begin(), keys.end());
  std::unordered_set<Allocation*> selected, remaining;
  for (auto key : keys) {
    out->bases.emplace(key, bases.at(key));
    const auto view = allocation_views.find(key);
    if (view == allocation_views.end()) continue;
    out->allocation_views.emplace(key, view->second);
    out->bytes = common::checked_add(out->bytes, view->second.charged_bytes, "staged view charge");
    selected.insert(view->second.allocation);
  }
  for (const auto& view : allocation_views)
    if (!selected_keys.count(view.first)) remaining.insert(view.second.allocation);
  std::vector<std::shared_ptr<Allocation>> remaining_owners;
  out->owners.reserve(owners.size());
  remaining_owners.reserve(owners.size());
  for (const auto& owner : owners) {
    if (selected.count(owner.get())) out->owners.push_back(owner);
    if (remaining.count(owner.get())) remaining_owners.push_back(owner);
  }
  // All potentially throwing allocations precede mutation. Prefix and suffix
  // can reference the same arena; physical capacity is retired only once.
  for (auto key : keys) {
    bases.erase(key);
    allocation_views.erase(key);
  }
  owners = std::move(remaining_owners);
  bytes -= out->bytes;
  out->ready = ready;
  out->ready_stream = ready_stream;
  out->ready_owner = ready_owner;
  out->timing = std::move(timing);
  timing.reset();
  out->device_timing = std::move(device_timing);
  device_timing.reset();
  return out;
}
void StagedInputs::consume(cudaStream_t compute) {
  for (const auto& entry : allocation_views)
    if (entry.second.generation != entry.second.allocation->generation)
      common::throw_runtime("stale input-slot generation");
  if (ready && ready_stream != compute)
    common::check_cuda(cudaStreamWaitEvent(compute, ready, 0), "wait for input prefetch");
  // The wait precedes every reader and subsequent async free on compute.
  for (auto& owner : owners) owner->buffer.stream = compute;
}
void StagedInputs::restore(std::unique_ptr<StagedInputs> prefix) {
  if (ready_owner != prefix->ready_owner)
    common::throw_runtime("cannot combine different input generations");
  bases.insert(prefix->bases.begin(), prefix->bases.end());
  allocation_views.insert(prefix->allocation_views.begin(), prefix->allocation_views.end());
  for (auto& owner : prefix->owners)
    if (std::none_of(owners.begin(), owners.end(), [&](const auto& existing) { return existing == owner; }))
      owners.push_back(owner);
  bytes = common::checked_add(bytes, prefix->bytes, "restored resident input lease");
  if (!timing && prefix->timing) timing = std::move(prefix->timing);
  if (!device_timing && prefix->device_timing) device_timing = std::move(prefix->device_timing);
}
void StagedInputs::mark_consumed(cudaStream_t compute) {
  for (auto& owner : owners) {
    // One reference belongs to the slot pool. A resident suffix is another
    // lease, so a prefix alone cannot publish the whole generation as consumed.
    if (owner.use_count() != 2) continue;
    common::check_cuda(cudaEventRecord(owner->consumed, compute), "record input slot last reader");
    owner->consumed_recorded = true;
    owner->consumed_stream = compute;
  }
  owners.clear();
  allocation_views.clear();
  bases.clear();
  bytes = 0;
}
InputPrefetch::InputPrefetch(bool enabled, cudaStream_t compute, std::size_t window_bytes,
                             std::size_t slot_limit, bool workspace_reuse)
    : enabled_(false), workspace_reuse_(workspace_reuse), compute_(compute), transfer_(compute),
      window_bytes_(window_bytes), slot_limit_(slot_limit) {
  if (enabled) enable_transfer();
}
void InputPrefetch::enable_transfer() {
  if (!enabled_) {
    cudaStream_t transfer = nullptr;
    cudaEvent_t dependency = nullptr;
    common::check_cuda(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking),
                       "create input prefetch stream");
    try {
      common::check_cuda(cudaEventCreateWithFlags(&dependency, cudaEventDisableTiming),
                         "create prefetch producer dependency");
      common::check_cuda(cudaEventRecord(dependency, compute_), "record input producer");
      common::check_cuda(cudaStreamWaitEvent(transfer, dependency, 0),
                         "order prefetch after caller producer");
    } catch (...) {
      if (dependency) cudaEventDestroy(dependency);
      cudaStreamDestroy(transfer);
      throw;
    }
    transfer_ = transfer;
    initial_dependency_ = dependency;
    enabled_ = true;
  }
}
InputPrefetch::~InputPrefetch() {
  bool transfer_complete = complete_;
  if (!complete_) {
    transfer_complete = cudaStreamSynchronize(transfer_) == cudaSuccess;
    if (!transfer_complete) cudaGetLastError();
  }
  for (auto& slot : bounce_) {
    if (slot.done) cudaEventDestroy(slot.done);
    if (workspace_reuse_ && transfer_complete)
      cache_pinned_input_window(slot.buffer, window_cache_generation_);
    free_owned_buffer(slot.buffer);
  }
  // Exceptional callers drain compute before this owner. Join recorded readers
  // before freeing on transfer, which remains alive through these releases.
  for (auto& slot : slots_) {
    if (slot->consumed_recorded && slot->consumed_stream != transfer_)
      cudaStreamWaitEvent(transfer_, slot->consumed, 0);
    slot->buffer.stream = transfer_;
  }
  slots_.clear();
  if (enabled_) cudaStreamDestroy(transfer_);
  if (initial_dependency_) cudaEventDestroy(initial_dependency_);
}
void InputPrefetch::drain() {
  common::check_cuda(cudaStreamSynchronize(transfer_), "drain input prefetch");
}
std::size_t InputPrefetch::pinned_bytes() const {
  return bounce_[0].buffer.bytes + bounce_[1].buffer.bytes;
}
void InputPrefetch::initialize_windows() {
  if (bounce_[0].buffer.ptr) return;
  window_bytes_ = std::min(window_bytes_, common::query_host_memory().available_bytes / 2);
  if (!window_bytes_) common::throw_runtime("no host memory available for pinned staging");
  for (;;) {
    if (workspace_reuse_) window_cache_generation_ = configure_pinned_input_windows(window_bytes_);
    bool retry = false;
    for (auto& slot : bounce_) {
      if (workspace_reuse_) slot.buffer = take_pinned_input_window(window_bytes_, window_cache_generation_);
      if (slot.buffer.ptr) continue;
      const auto status = cudaMallocHost(&slot.buffer.ptr, window_bytes_);
      if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        slot.buffer.ptr = nullptr;
        retry = true;
        break;
      }
      common::check_cuda(status, "allocate fixed pinned window");
      slot.buffer.bytes = window_bytes_;
      slot.buffer.location = MemoryLocation::HOST;
      slot.buffer.ownership = BufferOwnership::LIBRARY;
      slot.buffer.host_pinned = 1;
      slot.buffer.device = -1;
      ++pinned_allocations;
    }
    if (!retry) break;
    for (auto& slot : bounce_) free_owned_buffer(slot.buffer);
    ++pinned_retries;
    window_bytes_ /= 2;
    if (!window_bytes_) common::throw_runtime("cannot allocate pinned staging windows");
  }
  for (auto& slot : bounce_)
    common::check_cuda(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming),
                       "create pinned window event");
}
InputPrefetch::Bounce& InputPrefetch::acquire_window(
    const std::function<void()>& progress, bool metrics) {
  auto& slot = bounce_[cursor_++ % bounce_.size()];
  if (slot.busy) {
    const auto ready = cudaEventQuery(slot.done);
    if (ready == cudaErrorNotReady) {
      ++window_waits;
      // Window ownership depends only on its last DMA, never on codec completion.
      // Progress may finalize a ready codec, but must not wait for it here.
      if (progress) progress();
      const auto begin = metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      common::check_cuda(cudaEventSynchronize(slot.done), "reuse pinned prefetch window");
      if (metrics) wait_ms += common::wall_elapsed_ms(begin, std::chrono::steady_clock::now());
      if (progress) progress();
    } else {
      common::check_cuda(ready, "query pinned prefetch window");
    }
  }
  return slot;
}
void InputPrefetch::submit_copy(void* dst, const void* src, std::size_t bytes) {
  ++h2d_calls;
  h2d_bytes = common::checked_add(h2d_bytes, bytes, "input H2D bytes");
  common::copy_buffer_to_device_async(dst, src, bytes, transfer_, "input transfer");
}
std::size_t InputPrefetch::available_capacity(std::size_t rank) const {
  std::vector<std::size_t> free;
  for (const auto& slot : slots_)
    if (slot.use_count() == 1) free.push_back(slot->buffer.bytes);
  std::sort(free.begin(), free.end(), std::greater<std::size_t>());
  return rank < free.size() ? free[rank] : 0;
}
bool InputPrefetch::can_stage() const {
  return slots_.size() < slot_limit_ || available_capacity() != 0;
}
void InputPrefetch::retire_idle(MemoryBudget& memory, cudaStream_t compute) {
  for (auto it = slots_.begin(); it != slots_.end();) {
    auto& slot = *it;
    if (slot.use_count() != 1) { ++it; continue; }
    if (slot->consumed_recorded && slot->consumed_stream != compute)
      common::check_cuda(cudaStreamWaitEvent(compute, slot->consumed, 0), "retire consumed input slot");
    // Last transfer readiness has already been consumed before publishing this
    // slot. Empty/unpublished transfers are drained by stage's exception guard.
    const auto pointer = slot->buffer.ptr;
    slot->buffer.stream = compute;
    slot->buffer = common::DeviceBufferOwner{};
    memory.retire({pointer}, compute);
    it = slots_.erase(it);
  }
}
void InputPrefetch::retire_slots(MemoryBudget& memory, cudaStream_t compute) {
  retire_idle(memory, compute);
  if (!slots_.empty()) common::throw_runtime("input slot still has resident readers at retirement");
}
std::shared_ptr<StagedInputs::Allocation> InputPrefetch::acquire_slot(
    std::size_t bytes, MemoryBudget& memory) {
  for (auto& slot : slots_) {
    if (slot.use_count() != 1 || slot->buffer.bytes < bytes) continue;
    if (slot->consumed_recorded && slot->consumed_stream != transfer_)
      common::check_cuda(cudaStreamWaitEvent(transfer_, slot->consumed, 0), "reuse input slot after last reader");
    slot->consumed_recorded = false;
    ++slot->generation;
    ++slot_reuses;
    return slot;
  }
  if (slots_.size() >= slot_limit_) {
    if (!available_capacity()) common::throw_runtime("all input slots still have resident readers");
    // Growth never copies resident contents or overlaps old/new allocations.
    retire_idle(memory, transfer_);
    common::check_cuda(cudaStreamSynchronize(transfer_), "complete input slot capacity change");
    memory.collect();
    ++slot_growths;
  }
  auto slot = std::make_shared<StagedInputs::Allocation>(bytes, transfer_, workspace_reuse_,
                                                        memory.reusable_capacity_limit(bytes));
  memory.charge_reuse_surplus(bytes, slot->buffer.bytes);
  ++slot->generation;
  memory.observe(slot->buffer.ptr, slot->buffer.bytes, MemoryRole::STAGING);
  slots_.push_back(slot);
  if (peak_slot_capacities_.size() < slots_.size()) peak_slot_capacities_.resize(slots_.size());
  peak_slot_capacities_[slots_.size() - 1] =
      std::max(peak_slot_capacities_[slots_.size() - 1], slot->buffer.bytes);
  return slot;
}
void InputPrefetch::report(BatchPlannerReport& report) const {
  report.stream_count = enabled_ ? 2 : 1;
  report.stream_planned_batch_counts.resize(report.stream_count);
  report.stream_planned_tensor_counts.resize(report.stream_count);
  report.stream_planned_variable_bytes.resize(report.stream_count);
  report.stream_planned_total_bytes.resize(report.stream_count);
  report.effective_pinned_window_bytes = bounce_[0].buffer.bytes;
  report.input_slot_count = peak_slot_capacities_.size();
  report.input_slot_capacities = peak_slot_capacities_;
  report.input_slot_reuse_count = slot_reuses;
  report.input_slot_growth_count = slot_growths;
  report.input_slot_fallback_count = slot_fallbacks;
  report.pageable_fill_ms = fill_ms;
  report.pinned_window_wait_ms = wait_ms;
  report.input_slot_fallback_reason = fallback_reason;
  report.input_d2d_calls = d2d_calls;
  report.input_d2d_bytes = d2d_bytes;
  if (pinned_retries) report.pinned_window_limit_reason = "pinned_allocation_failure";
  else if (report.effective_pinned_window_bytes &&
           report.effective_pinned_window_bytes < report.planned_pinned_window_bytes)
    report.pinned_window_limit_reason = "host_available_memory";
}
std::unique_ptr<StagedInputs> InputPrefetch::stage(const std::vector<InputSpan>& inputs,
    MemoryBudget& memory, bool metrics, const std::function<void()>& progress) {
  auto out = std::make_unique<StagedInputs>();
  try {
    std::vector<InputSpan> pageable, direct;
    std::size_t arena_bytes = 0;
    for (const auto& input : inputs) {
      if ((!input.host && !input.device_copy) || !input.bytes) {
        out->bases.emplace(input.key, static_cast<const std::uint8_t*>(input.ptr));
        continue;
      }
      if (input.device_copy) {
        direct.push_back(input);
      } else {
        cudaPointerAttributes attr{};
        const auto status = cudaPointerGetAttributes(&attr, input.ptr);
        if (status == cudaErrorInvalidValue || status == cudaErrorInvalidDevicePointer)
          cudaGetLastError();
        else
          common::check_cuda(status, "query pinned input");
        (status == cudaSuccess && attr.type == cudaMemoryTypeHost ? direct : pageable).push_back(input);
      }
      arena_bytes = common::checked_add(arena_bytes, planner::input_staging_bytes(input.bytes), "input slot bytes");
    }
    if (!arena_bytes) return out;
    // Allocate the pair only once. Do not let a small first batch permanently
    // reduce the requested transfer capacity for the rest of the operation.
    if (!pageable.empty()) initialize_windows();
    auto owner = acquire_slot(arena_bytes, memory);
    out->owners.push_back(owner);
    out->bytes = arena_bytes;
    const bool host_work = !pageable.empty() || std::any_of(direct.begin(), direct.end(),
        [](const auto& input) { return input.host; });
    if (metrics && host_work) {
      out->timing.emplace();
      common::check_cuda(cudaEventRecord(out->timing->start, transfer_), "start input transfer");
    }
    struct TransferRun {
      InputSpan span;
      std::vector<InputSpan> fields;
      std::size_t charged = 0;
    };
    std::stable_sort(direct.begin(), direct.end(), [](const auto& a, const auto& b) {
      return reinterpret_cast<std::uintptr_t>(a.ptr) < reinterpret_cast<std::uintptr_t>(b.ptr);
    });
    std::vector<TransferRun> runs;
    for (const auto& input : direct) {
      const auto charge = planner::input_staging_bytes(input.bytes);
      if (!runs.empty() && input.source_region) {
        auto& last = runs.back();
        const auto displacement = reinterpret_cast<std::uintptr_t>(input.ptr) -
                                  reinterpret_cast<std::uintptr_t>(last.span.ptr);
        const auto end = common::checked_add(displacement, input.bytes, "pinned transfer end");
        if (input.host == last.span.host && input.source_region == last.span.source_region &&
            displacement >= last.span.bytes && displacement <= last.charged &&
            end <= common::checked_add(last.charged, charge, "pinned coalesced capacity") &&
            displacement % std::max<std::size_t>(1, input.alignment) == 0 &&
            input.registration_bytes == last.span.registration_bytes &&
            (!input.registration_bytes || input.registration_offset ==
                common::checked_add(last.span.registration_offset, displacement, "pinned region position"))) {
          last.span.bytes = end;
          last.charged += charge;
          last.fields.push_back(input);
          continue;
        }
      }
      runs.push_back({input, {input}, charge});
    }
    std::size_t offset = 0;
    const auto place = [&](const InputSpan& input, std::size_t destination) {
      const auto charged = planner::input_staging_bytes(input.bytes);
      out->bases.emplace(input.key, static_cast<const std::uint8_t*>(owner->buffer.ptr) + destination);
      out->allocation_views.emplace(input.key, StagedInputs::AllocationView{owner.get(), charged, owner->generation});
    };
    for (const auto& input : pageable) {
      place(input, offset);
      offset = common::checked_add(offset, planner::input_staging_bytes(input.bytes), "pageable slot offset");
    }
    for (const auto& run : runs) {
      for (const auto& field : run.fields)
        place(field, offset + reinterpret_cast<std::uintptr_t>(field.ptr) -
                             reinterpret_cast<std::uintptr_t>(run.span.ptr));
      offset = common::checked_add(offset, run.charged, "pinned slot offset");
    }
    std::vector<std::size_t> sizes;
    for (const auto& input : pageable) sizes.push_back(input.bytes);
    if (!sizes.empty()) {
      const auto windows = planner::plan_input_windows(sizes, window_bytes_);
      for (const auto& window : windows) {
        if (progress) progress();
        auto& bounce = acquire_window(progress, metrics);
        const auto begin = metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::size_t filled = 0;
        for (const auto& piece : window.pieces) {
          auto* dst = static_cast<std::uint8_t*>(bounce.buffer.ptr);
          const auto gap = piece.window_offset - filled;
          if (gap) std::memset(dst + filled, 0, gap);
          staging_padding_bytes = common::checked_add(staging_padding_bytes, gap, "input alignment bytes");
          std::memcpy(dst + piece.window_offset,
              static_cast<const std::uint8_t*>(pageable[piece.input].ptr) + piece.source_offset, piece.bytes);
          pageable_copy_bytes = common::checked_add(pageable_copy_bytes, piece.bytes, "pageable copied bytes");
          filled = piece.window_offset + piece.bytes;
        }
        if (metrics) fill_ms += common::wall_elapsed_ms(begin, std::chrono::steady_clock::now());
        submit_copy(static_cast<std::uint8_t*>(owner->buffer.ptr) + window.destination_offset,
                    bounce.buffer.ptr, window.bytes);
        common::check_cuda(cudaEventRecord(bounce.done, transfer_), "record pinned window completion");
        bounce.busy = true;
      }
    }
    for (const auto& run : runs) {
      const auto& input = run.span;
      if (!input.host) continue;
      for (std::size_t offset = 0; offset < input.bytes;) {
        if (progress) progress();
        auto bytes = input.bytes - offset;
        // Bound each DMA submission and never cross a host registration region.
        if (window_bytes_) bytes = std::min(bytes, window_bytes_);
        if (input.registration_bytes) {
          const auto position = common::checked_add(input.registration_offset, offset, "registered input offset");
          bytes = std::min(bytes, input.registration_bytes - position % input.registration_bytes);
        }
        submit_copy(const_cast<std::uint8_t*>(out->bases.at(input.key)) + offset,
                    static_cast<const std::uint8_t*>(input.ptr) + offset, bytes);
        offset += bytes;
      }
    }
    if (out->timing)
      common::check_cuda(cudaEventRecord(out->timing->stop, transfer_), "finish input transfer");
    for (const auto& run : runs) {
      const auto& input = run.span;
      if (input.host) continue;
      if (metrics && !out->device_timing) {
        out->device_timing.emplace();
        common::check_cuda(cudaEventRecord(out->device_timing->start, transfer_), "start device input alignment");
      }
      common::copy_device_to_device_async(const_cast<std::uint8_t*>(out->bases.at(input.key)),
          input.ptr, input.bytes, transfer_, "align compressed device input");
      d2d_bytes = common::checked_add(d2d_bytes, input.bytes, "aligned device input bytes");
      ++d2d_calls;
    }
    if (out->device_timing)
      common::check_cuda(cudaEventRecord(out->device_timing->stop, transfer_), "finish device input alignment");
    out->ready_owner = std::make_shared<StagedInputs::ReadyEvent>();
    // Same-stream consumers already follow these copies. Keep a CPU identity
    // token for split/retry leases; a CUDA event is needed only across streams.
    if (transfer_ != compute_)
      common::check_cuda(cudaEventCreateWithFlags(&out->ready_owner->event, cudaEventDisableTiming),
                         "create input readiness event");
    out->ready = out->ready_owner->event;
    out->ready_stream = transfer_;
    if (out->ready)
      common::check_cuda(cudaEventRecord(out->ready, transfer_), "record input ready");
    return out;
  } catch (...) {
    // Partial transfers must retire before leases/window owners unwind.
    drain();
    out->mark_consumed(transfer_);
    throw;
  }
}
}  // namespace tlrc::top::execution
