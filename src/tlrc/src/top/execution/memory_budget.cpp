#include "top/execution/memory_budget.h"
#include "common/common_internal.h"
#include "common/cuda_utils.h"
#include "common/workspace_pool.h"
#include "top/planner/execution_plan.h"
#include <algorithm>
#include <sstream>
#include <unordered_map>

namespace tlrc::top::execution {
std::size_t MemoryBudget::reusable_capacity_limit(std::size_t required) const {
  return planner::reusable_capacity_limit(required, reuse_surplus_);
}
void MemoryBudget::charge_reuse_surplus(std::size_t required, std::size_t actual) {
  if (actual < required || actual > reusable_capacity_limit(required))
    common::throw_runtime("temporary capacity exceeds planner-approved reuse limit");
  reuse_surplus_ -= actual - required;
}
common::DeviceBufferOwner MemoryBudget::allocate_temporary(std::size_t bytes, cudaStream_t stream, bool reuse) {
  auto out = reuse ? common::DeviceBufferOwner::make_reusable_stream_allocation(
                        bytes, device_, stream, reusable_capacity_limit(bytes))
                   : common::DeviceBufferOwner(bytes, stream, true);
  charge_reuse_surplus(bytes, out.bytes);
  return out;
}
MemoryBudget::~MemoryBudget() {
  for (auto& retirement : retirements_)
    if (retirement.event) cudaEventDestroy(retirement.event);
  for (auto event : ready_events_) cudaEventDestroy(event);
}
void MemoryBudget::observe(void* ptr, std::size_t capacity, MemoryRole role) {
  if (!ptr || !capacity) return;
  capacity = common::workspace_allocation_capacity(device_, ptr, capacity);
  const auto previous = allocations_.find(ptr);
  const auto old = previous == allocations_.end() ? AllocationRecord{} : previous->second;
  const auto next_total = common::checked_add(total_bytes_ - old.capacity, capacity,
                                               "live allocation capacities");
  // Insertion can throw; do not change counters until the record is stored.
  allocations_[ptr] = {capacity, role, ++generation_, false};
  total_bytes_ = next_total;
  role_bytes_[static_cast<std::size_t>(old.role)] -= old.capacity;
  if (old.retiring) retiring_bytes_[static_cast<std::size_t>(old.role)] -= old.capacity;
  role_bytes_[static_cast<std::size_t>(role)] += capacity;
  staging_peak_ = std::max(staging_peak_, bytes(MemoryRole::STAGING));
  output_peak_ = std::max(output_peak_, bytes(MemoryRole::OUTPUT));
}
void MemoryBudget::observe(const nvcomp_codec::BatchedCompressedBuffer& buffer) {
  std::unordered_map<void*, std::size_t> owners;
  if (!buffer.owned_device_allocations.empty()) {
    for (const auto& owner : buffer.owned_device_allocations)
      owners[owner.buffer.ptr] = std::max(owners[owner.buffer.ptr], owner.buffer.bytes);
  } else {
    for (const auto& owner : buffer.device_chunks)
      owners[owner.ptr] = std::max(owners[owner.ptr], owner.bytes);
  }
  for (const auto& owner : owners) observe(owner.first, owner.second, MemoryRole::RETAINED);
}
void MemoryBudget::retire(const std::vector<void*>& pointers, cudaStream_t stream) {
  Retirement retirement;
  for (auto ptr : pointers) {
    auto it = allocations_.find(ptr);
    if (it == allocations_.end() || it->second.retiring) continue;
    retirement.allocations.emplace_back(ptr, it->second.generation);
  }
  if (retirement.allocations.empty()) return;
  if (ready_events_.empty()) {
    common::check_cuda(cudaEventCreateWithFlags(&retirement.event, cudaEventDisableTiming),
                       "create memory retirement event");
  } else {
    retirement.event = ready_events_.back();
    ready_events_.pop_back();
  }
  try {
    common::check_cuda(cudaEventRecord(retirement.event, stream), "record memory retirement");
    retirements_.push_back(std::move(retirement));
  } catch (...) {
    cudaEventDestroy(retirement.event);
    throw;
  }
  for (const auto& owner : retirements_.back().allocations) {
    auto& allocation = allocations_.at(owner.first);
    if (allocation.retiring) continue;  // Duplicated pointer in one retirement.
    allocation.retiring = true;
    retiring_bytes_[static_cast<std::size_t>(allocation.role)] += allocation.capacity;
  }
}
void MemoryBudget::collect() {
  std::size_t index = 0;
  while (index < retirements_.size()) {
    auto it = retirements_.begin() + index;
    const auto status = cudaEventQuery(it->event);
    if (status == cudaErrorNotReady) {
      ++index;
      continue;
    }
    common::check_cuda(status, "query memory retirement");
    for (const auto& owner : it->allocations) {
      const auto allocation = allocations_.find(owner.first);
      if (allocation != allocations_.end() && allocation->second.generation == owner.second) {
        const auto& record = allocation->second;
        total_bytes_ -= record.capacity;
        role_bytes_[static_cast<std::size_t>(record.role)] -= record.capacity;
        retiring_bytes_[static_cast<std::size_t>(record.role)] -= record.capacity;
        allocations_.erase(allocation);
      }
    }
    ready_events_.push_back(it->event);
    // Retirement order is irrelevant; avoid moving every remaining entry.
    if (it != retirements_.end() - 1) *it = std::move(retirements_.back());
    retirements_.pop_back();
  }
}
std::size_t MemoryBudget::bytes() const {
  return total_bytes_;
}
std::size_t MemoryBudget::bytes(MemoryRole role) const {
  return role_bytes_[static_cast<std::size_t>(role)];
}
std::size_t MemoryBudget::active_bytes(MemoryRole role) const {
  return bytes(role) - retiring_bytes_[static_cast<std::size_t>(role)];
}
std::size_t MemoryBudget::free_bytes() const {
  std::size_t free = 0, total = 0;
  common::check_cuda(cudaMemGetInfo(&free, &total), "query live memory budget");
  return free;
}
std::size_t MemoryBudget::reclaim(std::size_t required, std::size_t available) {
  if (available >= required) return available;
  // No global shutdown and no live-buffer eviction. TLRC trims only cached
  // allocations; the existing pool waits for their release events if necessary.
  common::trim_workspace_reuse_pool_for_allocation(device_, required);
  available = free_bytes();
  if (available < required) {
    cudaMemPool_t pool = nullptr;
    common::check_cuda(cudaDeviceGetDefaultMemPool(&pool, device_), "query async allocation pool");
    common::check_cuda(cudaMemPoolTrimTo(pool, 0), "release unused async pool reservation");
    available = free_bytes();
  }
  return available;
}
std::string MemoryBudget::diagnostic(std::size_t required, const char* phase) const {
  std::ostringstream out;
  const auto pool = common::get_workspace_reuse_pool_stats(device_);
  out << "memory admission failed at " << phase << ": required_additional_bytes=" << required
      << ", cuda_free_bytes=" << free_bytes() << ", live_operation_bytes=" << bytes()
      << ", staging_bytes=" << bytes(MemoryRole::STAGING)
      << ", retained_output_capacity_bytes=" << bytes(MemoryRole::RETAINED)
      << ", pool_cached_bytes=" << pool.cached_bytes << ", pool_live_bytes=" << pool.live_bytes;
  return out.str();
}
void MemoryBudget::require(std::size_t required, std::size_t available, const char* phase) const {
  if (required > available) common::throw_runtime(diagnostic(required, phase));
}
}  // namespace tlrc::top::execution
