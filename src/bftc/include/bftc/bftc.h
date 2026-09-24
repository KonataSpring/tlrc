#pragma once

#include "bftc/runtime_info.h"
#include "bftc/nvcomp_codec.h"
#include "bftc/split_merge.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace bftc {

inline constexpr int kCompressionPackageVersion = 6;

enum class CompressionMode {
  NONE = 0,   // Preserve original storage bytes; no split or codec.
  EXP = 1,    // Split; compress EXP, keep SM raw (default).
  SM = 2,     // Split; keep EXP raw, compress SM.
  BOTH = 3,   // Split; compress EXP and SM independently.
  DIRECT = 4  // Compress original storage bytes without split/merge.
};

enum class ExecutionMode {
  SEQUENTIAL = 0,
  // Value 1 (retired SINGLE_STREAM) is not accepted.
  MULTI_STREAM = 2
};

enum class MemoryLocation {
  HOST = 0,
  DEVICE = 1
};

enum class BufferOwnership {
  EXTERNAL = 0,
  LIBRARY = 1
};

enum class PackageLoadTarget {
  HOST_MMAP = 0,
  DEVICE_STAGED = 1
};

enum class PackageLoadStagingMemory {
  PINNED = 0,
  PAGEABLE = 1
};

enum class PackagePayloadKind {
  EXP = 0,
  SM = 1
};

struct TensorInfo {
  std::string name;
  std::size_t tensor_index = 0;
  std::string layer_name;

  TensorPrecision precision = TensorPrecision::BF16;
  TensorLayout layout{};

  std::size_t storage_byte_offset = 0;
  std::size_t storage_byte_size = 0;
};

struct TensorInputView {
  void* ptr = nullptr;
  std::size_t storage_byte_size = 0;
  TensorPrecision precision = TensorPrecision::BF16;
  TensorLayout layout{};
  std::string name;
  std::string layer_name;
  std::size_t tensor_index = 0;
};

struct TensorOutputView {
  void* ptr = nullptr;
  std::size_t storage_byte_size = 0;
  TensorPrecision precision = TensorPrecision::BF16;
  TensorLayout layout{};
  std::string name;
  std::string layer_name;
  std::size_t tensor_index = 0;
};

struct SplitMergeOptions {
  int gpu = 0;
  int use_default_stream = 0;
};

struct SchedulerOptions {
  ExecutionMode execution_mode = ExecutionMode::MULTI_STREAM;
  // Disable only lookahead/transfer overlap, retaining the same batched compute
  // and pinned staging mechanisms. Does not restore the retired SINGLE_STREAM.
  int enable_input_prefetch = 1;
  // Fraction of available CPU RAM reserved for the two reusable pinned windows.
  double pinned_memory_fraction = 0.90;
  // Per CPU bounce window; supported requested sizes are 64/128/256/512 MiB.
  std::size_t input_staging_window_bytes = 128ull * 1024ull * 1024ull;

  // Fraction of current free GPU memory available to auto byte-aware batching.
  double batch_memory_fraction = 0.90;

  BatchedCodecBackend batched_codec_backend = BatchedCodecBackend::LOW_LEVEL;

  // Defaults to disabled to minimize peak memory. When enabled, bftc
  // may keep stream-ordered internal temporary workspaces between batches.
  // Temporary codec buffers can be retained in the workspace pool:
  //   acquire from the workspace buffer pool, release with the producing stream,
  //   and keep final package payloads outside the pool.
  // It does not change package ownership or make final EXP/SM payloads reusable.
  // Completed input windows may be cached (two windows at the effective size).
  int workspace_reuse = 0;
  // Opt-in pinned HOST allocations for library-owned HOST compression package
  // payloads. External caller-provided HOST buffers are never registered or
  // replaced.
  int pinned_host_outputs = 0;
  int use_default_stream = 0;

  cudaStream_t external_stream = nullptr;
};

struct ReportOptions {
  // When set to 0, the library skips report construction and all
  // timing/statistics collection. When set to 1, the library records the full
  // report, including timings and per-tensor metrics.
  int generate_report = 0;
};

enum class StoredPartKind {
  RAW = 0,
  COMPRESSED = 1
};

struct TensorPartDescriptor {
  std::size_t tensor_index = 0;
  std::string name;
  std::string layer_name;

  TensorPrecision precision = TensorPrecision::BF16;
  TensorLayout layout{};

  std::size_t source_storage_byte_offset = 0;
  std::size_t source_storage_byte_size = 0;

  StoredPartKind exp_storage_kind = StoredPartKind::COMPRESSED;
  BatchedCodecBackend exp_codec_backend = BatchedCodecBackend::LOW_LEVEL;
  DataType exp_codec_data_type = DataType::CHAR;
  bool direct_byte_fallback = false;
  std::size_t exp_logical_bytes = 0;
  std::size_t exp_stored_bytes = 0;
  std::size_t exp_payload_offset = 0;
  std::vector<std::uint32_t> exp_low_level_subchunk_compressed_sizes;

  StoredPartKind sm_storage_kind = StoredPartKind::RAW;
  BatchedCodecBackend sm_codec_backend = BatchedCodecBackend::LOW_LEVEL;
  std::vector<std::uint32_t> sm_low_level_subchunk_compressed_sizes;
  std::size_t sm_logical_bytes = 0;
  std::size_t sm_stored_bytes = 0;
  std::size_t sm_payload_offset = 0;
};

struct CompressionPackageMeta {
  int version = kCompressionPackageVersion;
  CompressionMode compression_mode = CompressionMode::EXP;

  CodecOptions codec_opts{};

  std::size_t original_packed_storage_bytes = 0;
  std::size_t tensor_count = 0;

  std::size_t exp_payload_bytes = 0;
  std::size_t sm_payload_bytes = 0;
  bool payload_holes = false;
  int payload_alignment = 1;

  std::vector<TensorPartDescriptor> tensors;
};

struct OwnedBuffer {
  void* ptr = nullptr;
  std::size_t bytes = 0;
  MemoryLocation location = MemoryLocation::DEVICE;
  BufferOwnership ownership = BufferOwnership::LIBRARY;
  int device = -1;
  int host_pinned = 0;
  std::shared_ptr<void> owner;
};

using PackageBufferAllocator =
    std::function<OwnedBuffer(PackagePayloadKind, std::size_t, MemoryLocation)>;

struct CompressionPackage {
  OwnedBuffer exp_payload;
  OwnedBuffer sm_payload;
  CompressionPackageMeta meta;
};

// A borrowed in-memory section range. Offsets address the logical EXP/SM
// sections in metadata; each stored tensor field must fit in one segment.
// buffer.owner, when supplied, is retained through synchronous completion.
// Registration fields describe host DMA boundaries, not a storage format.
struct PayloadSegment {
  std::size_t offset = 0;
  OwnedBuffer buffer;
  std::size_t host_registration_offset = 0;
  std::size_t host_registration_bytes = 0;
};

// Canonical BFTCPK01 container layout. The container is always laid out as
// [fixed header][binary metadata][EXP payload][SM payload]. Inspectors accept
// backing storage larger than total_bytes so capacity-sized cache buffers can
// be validated without first compacting them.
struct CompressionPackageContainerInfo {
  CompressionPackageMeta meta;
  std::size_t meta_offset = 0;
  std::size_t meta_bytes = 0;
  std::size_t exp_offset = 0;
  std::size_t exp_bytes = 0;
  std::size_t sm_offset = 0;
  std::size_t sm_bytes = 0;
  std::size_t total_bytes = 0;
};

struct PackageLoadOptions {
  PackageLoadTarget target = PackageLoadTarget::DEVICE_STAGED;
  int gpu = 0;
  std::size_t staging_chunk_bytes = 512ull * 1024ull * 1024ull;
  PackageLoadStagingMemory staging_memory = PackageLoadStagingMemory::PINNED;
  int use_default_stream = 0;
  cudaStream_t external_stream = nullptr;
  // Package I/O timing/statistics collection. This is separate from
  // ReportOptions.generate_report, which controls split/compress/decompress
  // compute reports.
  int collect_io_metrics = 0;
  PackageBufferAllocator package_buffer_allocator;
};

struct PackageLoadResult {
  CompressionPackage package;
  double total_wall_ms = 0.0;
  double meta_read_ms = 0.0;
  double payload_read_ms = 0.0;
  double host_to_device_ms = 0.0;
  double device_alloc_ms = 0.0;
  double staging_alloc_ms = 0.0;
  double staging_free_ms = 0.0;
  double event_create_ms = 0.0;
  double event_destroy_ms = 0.0;
  double payload_open_ms = 0.0;
  double exp_payload_read_ms = 0.0;
  double sm_payload_read_ms = 0.0;
  double exp_host_to_device_ms = 0.0;
  double sm_host_to_device_ms = 0.0;
  std::size_t exp_bytes = 0;
  std::size_t sm_bytes = 0;
  std::size_t meta_bytes = 0;
  std::size_t effective_staging_chunk_bytes = 0;
  std::size_t staging_slot_count = 0;
  std::size_t payload_chunk_count = 0;
  std::size_t exp_payload_chunk_count = 0;
  std::size_t sm_payload_chunk_count = 0;
};

struct PackageSaveOptions {
  int gpu = 0;
  std::size_t staging_chunk_bytes = 512ull * 1024ull * 1024ull;
  int use_default_stream = 0;
  cudaStream_t external_stream = nullptr;
  // Package I/O timing/statistics collection.
  int collect_io_metrics = 0;
};

struct PackageSaveResult {
  double total_wall_ms = 0.0;
  double meta_write_ms = 0.0;
  double payload_write_ms = 0.0;
  double device_to_host_ms = 0.0;
  std::size_t file_bytes = 0;
  std::size_t meta_bytes = 0;
  std::size_t exp_bytes = 0;
  std::size_t sm_bytes = 0;
  std::size_t payload_chunk_count = 0;
};

struct TensorTaskMetrics {
  std::size_t tensor_index = 0;
  std::string name;

  std::size_t source_storage_bytes = 0;
  std::size_t exp_logical_bytes = 0;
  std::size_t exp_stored_bytes = 0;
  std::size_t sm_bytes = 0;

  double split_ms = 0.0;
  double compress_ms = 0.0;
  double decompress_ms = 0.0;
  double merge_ms = 0.0;
  double total_ms = 0.0;

  double compression_ratio_exp = 0.0;
};

struct BatchPlannerBatchReport {
  std::size_t round_index = 0;
  std::size_t stream_index = 0;
  std::size_t batch_index = 0;

  // Range in the stream-local execution order for this batch.
  std::size_t begin = 0;
  std::size_t end = 0;
  std::size_t tensor_count = 0;

  std::size_t estimated_variable_bytes = 0;
  // Variable bytes excluding retained session workspace. Planner decisions
  // use this value plus the component-wise maxima of workspace already held
  // by the session and workspace required by the current batch.
  std::size_t estimated_non_workspace_variable_bytes = 0;
  // Estimated bytes for this batch in the planner decision context. This is
  // the value used to accept/reject the batch against byte_budget, not a
  // measured CUDA peak. For compression it includes fixed cost, final SM
  // payload, retained EXP output before this round, and this batch's variable
  // phase estimate. Reusable backend sessions use a workspace-aware variant
  // to avoid counting already-retained session workspace twice. For
  // decompression this is fixed cost plus the batch
  // variable phase estimate; compressed package payload bytes are treated as
  // pre-existing input.
  std::size_t estimated_total_bytes = 0;
  std::size_t byte_budget = 0;

  std::size_t estimated_exp_tmp_bytes = 0;
  std::size_t estimated_sm_tmp_bytes = 0;
  // For decompression this reports compressed EXP input bytes referenced by
  // the batch, but those bytes are not counted as temporary variable memory.
  std::size_t estimated_exp_stored_bytes = 0;
  std::size_t estimated_compressed_output_bound_bytes = 0;
  std::size_t estimated_aux_bytes = 0;
  std::size_t estimated_retained_output_bytes = 0;
  std::size_t estimated_retained_workspace_bytes = 0;
  // Internal decomposition used to reconstruct retained-session peaks without
  // assuming that all workspace components reach their maxima in one batch.
  std::size_t estimated_retained_codec_workspace_bytes = 0;
  std::size_t estimated_retained_aux_workspace_bytes = 0;
  std::size_t estimated_retained_intermediate_workspace_bytes = 0;
  std::size_t estimated_retained_pack_workspace_bytes = 0;
  // Internal decomposition used to reconstruct session-retained maxima.
  std::size_t estimated_retained_pack_tensor_workspace_bytes = 0;
  std::size_t estimated_retained_pack_subchunk_workspace_bytes = 0;
  std::size_t estimated_retained_compaction_workspace_bytes = 0;
  std::size_t estimated_retained_bound_output_workspace_bytes = 0;
  std::size_t estimated_pack_phase_bytes = 0;
  std::size_t estimated_compact_phase_bytes = 0;
  std::size_t estimated_split_phase_bytes = 0;
  std::size_t estimated_codec_phase_bytes = 0;
  std::string estimated_bound_source;

  std::size_t actual_scratch_peak_bytes = 0;
  std::size_t actual_scratch_total_allocated_bytes = 0;
  std::size_t actual_scratch_allocation_count = 0;
  std::size_t actual_scratch_free_count = 0;
  std::size_t actual_scratch_max_single_allocation_bytes = 0;

  std::size_t input_storage_bytes = 0;
  std::size_t exp_logical_bytes = 0;
  std::size_t sm_logical_bytes = 0;
  std::size_t exp_stored_bytes = 0;

  double split_ms = 0.0;
  double compress_ms = 0.0;
  double decompress_ms = 0.0;
  double merge_ms = 0.0;
  double total_ms = 0.0;

  int from_oom_retry = 0;
  std::size_t retry_depth = 0;

  // Internal task indices in the planner's task array.
  std::vector<std::size_t> task_indices;
  // Public tensor_index values from TensorInputView/TensorOutputView metadata.
  std::vector<std::size_t> tensor_indices;
  std::vector<std::string> tensor_names;
  std::vector<std::string> layer_names;
};

struct BatchPlannerReport {
  double runtime_planning_ms = 0;
  double resource_query_ms = 0;
  std::size_t batch_estimate_evaluations = 0;
  std::size_t host_available_bytes = 0;
  std::size_t host_staging_budget_bytes = 0;
  std::size_t planned_pinned_window_bytes = 0;
  std::size_t requested_pinned_window_bytes = 0;
  std::size_t effective_pinned_window_bytes = 0;
  std::string pinned_window_limit_reason;
  std::string input_slot_fallback_reason;
  std::size_t input_slot_count = 0;
  std::size_t input_slot_reuse_count = 0;
  std::size_t input_slot_growth_count = 0;
  std::size_t input_slot_fallback_count = 0;
  std::vector<std::size_t> input_slot_capacities;
  double pageable_fill_ms = 0.0;
  double pinned_window_wait_ms = 0.0;
  std::size_t lookahead_reserve_bytes = 0;
  int dma_async_engine_count = 0;
  bool host_cgroup_limited = false;
  std::size_t input_h2d_calls = 0;
  std::size_t input_h2d_bytes = 0;
  std::size_t input_staging_padding_bytes = 0;
  std::size_t pageable_staging_copy_bytes = 0;
  std::size_t pinned_staging_allocation_count = 0;
  std::size_t pinned_staging_retry_count = 0;
  std::size_t pinned_window_wait_count = 0;
  std::size_t prefetched_batch_count = 0;
  std::size_t prefetch_deferred_count = 0;
  std::size_t pinned_staging_peak_bytes = 0;
  std::size_t staging_peak_bytes = 0;
  std::size_t output_d2h_bytes = 0;
  std::size_t output_d2h_calls = 0;
  std::size_t output_staging_peak_bytes = 0;
  std::size_t restore_progress_completions = 0;
  std::size_t restore_decode_lease_release_count = 0;
  std::size_t restore_merge_lease_release_count = 0;
  std::size_t adopted_payload_bytes = 0;
  std::size_t assembly_device_copy_bytes = 0;
  // Conservatively includes already-enqueued frees whose events are not ready.
  std::size_t staging_bytes_at_assembly = 0;
  std::size_t retired_session_bytes = 0;
  std::size_t retained_output_capacity_bytes = 0;
  std::size_t assembly_required_additional_bytes = 0;
  std::size_t memory_admission_replans = 0;
  int enabled = 0;
  ExecutionMode execution_mode = ExecutionMode::MULTI_STREAM;

  std::size_t task_count = 0;
  std::size_t stream_count = 0;
  std::size_t max_rounds = 0;

  std::size_t resolved_byte_budget = 0;
  std::size_t fixed_cost_bytes = 0;
  std::string budget_source;
  std::size_t cuda_free_mem_bytes = 0;
  std::size_t cuda_total_mem_bytes = 0;
  double batch_memory_fraction = 0.0;
  std::size_t batch_memory_fraction_scaled_bytes = 0;
  std::size_t usable_memory_bytes = 0;

  std::size_t planned_batch_count = 0;
  std::size_t executed_batch_count = 0;
  std::size_t max_estimated_batch_bytes = 0;

  std::size_t estimated_final_exp_payload_bytes = 0;
  std::size_t estimated_final_sm_payload_bytes = 0;
  std::size_t estimated_retained_exp_output_bytes = 0;
  std::size_t estimated_package_assembly_peak_bytes = 0;
  std::size_t max_estimated_round_global_bytes = 0;
  std::size_t max_estimated_global_memory_bytes = 0;
  int estimated_global_peak_exceeds_budget = 0;

  std::size_t max_actual_scratch_peak_bytes = 0;
  std::size_t total_actual_scratch_allocated_bytes = 0;
  std::size_t total_actual_scratch_allocation_count = 0;

  std::vector<std::size_t> stream_planned_batch_counts;
  std::vector<std::size_t> stream_planned_tensor_counts;
  std::vector<std::size_t> stream_planned_variable_bytes;
  std::vector<std::size_t> stream_planned_total_bytes;

  std::vector<std::size_t> round_planned_active_stream_counts;
  std::vector<std::size_t> round_planned_variable_bytes;
  std::vector<std::size_t> round_planned_total_bytes;
  std::vector<std::size_t> round_planned_retained_output_before_bytes;
  std::vector<std::size_t> round_planned_retained_output_after_bytes;
  std::vector<std::size_t> round_planned_retained_workspace_before_bytes;
  std::vector<std::size_t> round_planned_retained_workspace_after_bytes;
  std::vector<std::size_t> round_planned_global_bytes;

  std::size_t oom_retry_count = 0;
  std::size_t oom_retry_split_count = 0;
  std::size_t oom_retry_max_depth = 0;
  std::size_t split_merge_oom_retry_count = 0;
  std::size_t split_merge_oom_retry_split_count = 0;
  std::size_t split_merge_oom_retry_max_depth = 0;

  // planned_batches records the original planner decisions. executed_batches
  // records the actual leaves that ran after OOM retry splitting, and is the
  // authoritative source for runtime timings and actual scratch observations.
  std::vector<BatchPlannerBatchReport> planned_batches;
  std::vector<BatchPlannerBatchReport> executed_batches;
};

struct LibraryRunReport {
  CompressionMode compression_mode = CompressionMode::EXP;
  // Per original tensor, in report.per_tensor order; DIRECT may mix dtypes.
  std::vector<DataType> codec_data_types;
  std::vector<bool> direct_byte_fallbacks;
  RunMetrics summary{};
  std::vector<TensorTaskMetrics> per_tensor;
  BatchPlannerReport batch_planner{};

  CodecRuntimeInfo codec_runtime_info{};
};

struct CompressTensorViewsRequest {
  std::vector<TensorInputView> tensors;
  CompressionMode compression_mode = CompressionMode::EXP;
  // Input tensor view locations are auto-detected from each view ptr. The
  // library stages HOST inputs to DEVICE when required by the execution path.
  MemoryLocation output_location = MemoryLocation::DEVICE;

  SplitMergeOptions split_merge_opts{};
  CodecOptions codec_opts{};
  SchedulerOptions scheduler_opts{};
  ReportOptions report_opts{};
  PackageBufferAllocator package_buffer_allocator;
};

struct CompressTensorViewsResult {
  CompressionPackage package;
  std::optional<LibraryRunReport> report;
};

// Allocated after actual encoded sizes are known. Destinations are HOST-only;
// omitted tensors must be explicitly discarded. The allocator owns admission.
struct PayloadDestinations {
  std::vector<PayloadSegment> exp_segments;
  std::vector<PayloadSegment> sm_segments;
  std::vector<std::size_t> discarded_tensor_indices;
};
using PayloadSegmentAllocator = std::function<PayloadDestinations(const CompressionPackageMeta&)>;
struct CompressToSegmentsResult {
  CompressionPackageMeta meta;
  std::optional<LibraryRunReport> report;
};
CompressToSegmentsResult tensors_split_compress_to_segments(
    const CompressTensorViewsRequest&, const PayloadSegmentAllocator&);

struct DecompressSelection {
  std::vector<std::string> tensor_names;
  std::vector<std::string> layer_names;
  std::vector<std::size_t> tensor_indices;
  int decompress_all = 1;
};

struct DecompressIntoTensorViewsRequest {
  // Package payload locations are auto-detected from package.exp_payload.ptr
  // and package.sm_payload.ptr. Output tensor view locations are auto-detected
  // from each output ptr. The library stages HOST inputs/outputs to DEVICE when
  // required by the execution path.
  CompressionPackage package;
  // Use either the flat buffer or segments for each section, never both.
  std::vector<PayloadSegment> exp_segments;
  std::vector<PayloadSegment> sm_segments;
  std::vector<TensorOutputView> outputs;
  DecompressSelection selection{};

  SplitMergeOptions split_merge_opts{};
  SchedulerOptions scheduler_opts{};
  ReportOptions report_opts{};
};

struct DecompressIntoTensorViewsResult {
  std::optional<LibraryRunReport> report;
};

CompressTensorViewsResult tensors_split_compress(const CompressTensorViewsRequest& req);

DecompressIntoTensorViewsResult tensors_decompress_merge(
    const DecompressIntoTensorViewsRequest& req);

std::vector<std::uint8_t> serialize_compression_package_meta_binary(
    const CompressionPackageMeta& meta);
CompressionPackageMeta deserialize_compression_package_meta_binary(
    const void* data,
    std::size_t size);
// Serialize the canonical BFTCPK01 fixed header and binary metadata. Payloads
// are deliberately excluded so callers can stream or view them independently.
std::vector<std::uint8_t> serialize_compression_package_container_prefix(
    const CompressionPackageMeta& meta);
// host_data must be CPU-readable and span available_bytes. This header-only
// path validates the canonical section layout without decoding metadata.
std::size_t compression_package_container_declared_size(
    const void* host_data,
    std::size_t available_bytes);
// Full CPU-side inspection. Metadata is decoded and validated, while EXP and
// SM remain in caller-owned storage and are addressed through returned offsets.
CompressionPackageContainerInfo inspect_compression_package_container(
    const void* host_data,
    std::size_t available_bytes);

void free_owned_buffer(OwnedBuffer& buf) noexcept;
void free_compression_package(CompressionPackage& pkg) noexcept;

// RAII owner for a single library-owned buffer. Prefer this in C++ code when an
// OwnedBuffer has a local lifetime; keep passing plain OwnedBuffer across public
// API boundaries for compatibility.
class OwnedBufferOwner {
 public:
  OwnedBufferOwner() = default;

  explicit OwnedBufferOwner(OwnedBuffer&& buffer) : buffer_(std::move(buffer)) {
    buffer = OwnedBuffer{};
  }

  ~OwnedBufferOwner() noexcept {
    reset();
  }

  OwnedBufferOwner(const OwnedBufferOwner&) = delete;
  OwnedBufferOwner& operator=(const OwnedBufferOwner&) = delete;

  OwnedBufferOwner(OwnedBufferOwner&& other) noexcept
      : buffer_(std::move(other.buffer_)) {
    other.buffer_ = OwnedBuffer{};
  }

  OwnedBufferOwner& operator=(OwnedBufferOwner&& other) noexcept {
    if (this != &other) {
      reset();
      buffer_ = std::move(other.buffer_);
      other.buffer_ = OwnedBuffer{};
    }
    return *this;
  }

  OwnedBuffer& get() { return buffer_; }
  const OwnedBuffer& get() const { return buffer_; }

  OwnedBuffer* operator->() { return &buffer_; }
  const OwnedBuffer* operator->() const { return &buffer_; }

  OwnedBuffer& operator*() { return buffer_; }
  const OwnedBuffer& operator*() const { return buffer_; }

  void reset(OwnedBuffer&& buffer = OwnedBuffer{}) noexcept {
    if (&buffer == &buffer_) {
      return;
    }
    free_owned_buffer(buffer_);
    buffer_ = std::move(buffer);
    buffer = OwnedBuffer{};
  }

  OwnedBuffer release() {
    OwnedBuffer out = std::move(buffer_);
    buffer_ = OwnedBuffer{};
    return out;
  }

 private:
  OwnedBuffer buffer_{};
};

// RAII owner for callers that want C++ lifetime semantics instead of manually
// calling free_compression_package(). This is an additive helper: all existing
// APIs still return/accept plain CompressionPackage.
class CompressionPackageOwner {
 public:
  CompressionPackageOwner() = default;

  explicit CompressionPackageOwner(CompressionPackage&& package)
      : package_(std::move(package)) {
    package = CompressionPackage{};
  }

  ~CompressionPackageOwner() noexcept {
    reset();
  }

  CompressionPackageOwner(const CompressionPackageOwner&) = delete;
  CompressionPackageOwner& operator=(const CompressionPackageOwner&) = delete;

  CompressionPackageOwner(CompressionPackageOwner&& other) noexcept
      : package_(std::move(other.package_)) {
    other.package_ = CompressionPackage{};
  }

  CompressionPackageOwner& operator=(CompressionPackageOwner&& other) noexcept {
    if (this != &other) {
      reset();
      package_ = std::move(other.package_);
      other.package_ = CompressionPackage{};
    }
    return *this;
  }

  CompressionPackage& get() { return package_; }
  const CompressionPackage& get() const { return package_; }

  CompressionPackage* operator->() { return &package_; }
  const CompressionPackage* operator->() const { return &package_; }

  CompressionPackage& operator*() { return package_; }
  const CompressionPackage& operator*() const { return package_; }

  void reset(CompressionPackage&& package = CompressionPackage{}) noexcept {
    if (&package == &package_) {
      return;
    }
    free_compression_package(package_);
    package_ = std::move(package);
    package = CompressionPackage{};
  }

  CompressionPackage release() {
    CompressionPackage out = std::move(package_);
    package_ = CompressionPackage{};
    return out;
  }

 private:
  CompressionPackage package_{};
};

PackageLoadResult load_compression_package_from_file(
    const std::string& package_path,
    const PackageLoadOptions& opts = PackageLoadOptions{});
PackageSaveResult save_compression_package_to_file(
    const CompressionPackage& package,
    const std::string& package_path,
    const PackageSaveOptions& opts = PackageSaveOptions{});

// Drain and free cached device workspaces, pinned codec controls and input windows
// while CUDA is still alive. Call only at a quiescent boundary. Recommended for
// callers that opt in to workspace_reuse=1 and want deterministic teardown
// (e.g., register via std::atexit before the CUDA runtime is destroyed). It is
// safe to call even when no buffers are cached.
//
// The library's static destructor intentionally avoids CUDA API calls; cached
// device memory not reclaimed via this entry point will be reclaimed by the
// driver during context teardown.
void shutdown_workspace_pool();

} // namespace bftc
