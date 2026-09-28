#include "bindings.h"

#include <pybind11/stl.h>

namespace tlrc::python {

void bind_reports(py::module_& m) {
  py::class_<RunMetrics>(m, "RunMetrics")
      .def(py::init<>())
      .def_readwrite("split_ms", &RunMetrics::split_ms)
      .def_readwrite("compress_ms", &RunMetrics::compress_ms)
      .def_readwrite("decompress_ms", &RunMetrics::decompress_ms)
      .def_readwrite("merge_ms", &RunMetrics::merge_ms)
      .def_readwrite("validation_ms", &RunMetrics::validation_ms)
      .def_readwrite("selection_ms", &RunMetrics::selection_ms)
      .def_readwrite("plan_ms", &RunMetrics::plan_ms)
      .def_readwrite(
          "host_to_device_stage_ms",
          &RunMetrics::host_to_device_stage_ms)
      .def_readwrite("device_to_device_stage_ms", &RunMetrics::device_to_device_stage_ms)
      .def_readwrite(
          "device_to_host_stage_ms",
          &RunMetrics::device_to_host_stage_ms)
      .def_readwrite("output_alloc_ms", &RunMetrics::output_alloc_ms)
      .def_readwrite("python_marshal_ms", &RunMetrics::python_marshal_ms)
      .def_readwrite("write_ms", &RunMetrics::write_ms)
      .def_readwrite("read_ms", &RunMetrics::read_ms)
      .def_readwrite("package_assembly_ms", &RunMetrics::package_assembly_ms)
      .def_readwrite(
          "codec_finalize_sync_ms",
          &RunMetrics::codec_finalize_sync_ms)
      .def_readwrite("total_ms", &RunMetrics::total_ms)
      .def_readwrite("compression_ratio", &RunMetrics::compression_ratio)
      .def_readwrite(
          "compression_throughput_gbs",
          &RunMetrics::compression_throughput_gbs)
      .def_readwrite(
          "decompression_throughput_gbs",
          &RunMetrics::decompression_throughput_gbs)
      .def_readwrite(
          "uncompressed_size_bytes",
          &RunMetrics::uncompressed_size_bytes)
      .def_readwrite("compressed_size_bytes", &RunMetrics::compressed_size_bytes)
      .def_readwrite(
          "compression_ratio_vs_original",
          &RunMetrics::compression_ratio_vs_original)
      .def_readwrite(
          "compression_throughput_gbs_vs_original",
          &RunMetrics::compression_throughput_gbs_vs_original)
      .def_readwrite(
          "decompression_throughput_gbs_vs_original",
          &RunMetrics::decompression_throughput_gbs_vs_original)
      .def_readwrite("original_storage_bytes", &RunMetrics::original_storage_bytes)
      .def_readwrite("verify_status", &RunMetrics::verify_status);

  py::class_<TensorTaskMetrics>(m, "TensorTaskMetrics")
      .def(py::init<>())
      .def_readwrite("tensor_index", &TensorTaskMetrics::tensor_index)
      .def_readwrite("name", &TensorTaskMetrics::name)
      .def_readwrite(
          "source_storage_bytes",
          &TensorTaskMetrics::source_storage_bytes)
      .def_readwrite("exp_logical_bytes", &TensorTaskMetrics::exp_logical_bytes)
      .def_readwrite("exp_stored_bytes", &TensorTaskMetrics::exp_stored_bytes)
      .def_readwrite("sm_bytes", &TensorTaskMetrics::sm_bytes)
      .def_readwrite("split_ms", &TensorTaskMetrics::split_ms)
      .def_readwrite("compress_ms", &TensorTaskMetrics::compress_ms)
      .def_readwrite("decompress_ms", &TensorTaskMetrics::decompress_ms)
      .def_readwrite("merge_ms", &TensorTaskMetrics::merge_ms)
      .def_readwrite("total_ms", &TensorTaskMetrics::total_ms)
      .def_readwrite(
          "compression_ratio_exp",
          &TensorTaskMetrics::compression_ratio_exp);

  py::class_<CodecRuntimeInfo>(m, "CodecRuntimeInfo")
      .def(py::init<>())
      .def_readwrite("algorithm", &CodecRuntimeInfo::algorithm)
      .def_readwrite("execution_kind", &CodecRuntimeInfo::execution_kind)
      .def_readwrite(
          "requested_batched_backend",
          &CodecRuntimeInfo::requested_batched_backend)
      .def_readwrite(
          "effective_batched_backend",
          &CodecRuntimeInfo::effective_batched_backend)
      .def_readwrite("bitstream_mode", &CodecRuntimeInfo::bitstream_mode)
      .def_readwrite("decompress_backend", &CodecRuntimeInfo::decompress_backend)
      .def_readwrite("used_batched_codec", &CodecRuntimeInfo::used_batched_codec)
      .def_readwrite("nvcomp_version", &CodecRuntimeInfo::nvcomp_version)
      .def_readwrite("nvcomp_cudart_version", &CodecRuntimeInfo::nvcomp_cudart_version)
      .def_readwrite("note", &CodecRuntimeInfo::note);

  py::class_<BatchPlannerBatchReport>(m, "BatchPlannerBatchReport")
      .def(py::init<>())
      .def_readwrite("round_index", &BatchPlannerBatchReport::round_index)
      .def_readwrite("stream_index", &BatchPlannerBatchReport::stream_index)
      .def_readwrite("batch_index", &BatchPlannerBatchReport::batch_index)
      .def_readwrite("begin", &BatchPlannerBatchReport::begin)
      .def_readwrite("end", &BatchPlannerBatchReport::end)
      .def_readwrite("tensor_count", &BatchPlannerBatchReport::tensor_count)
      .def_readwrite(
          "estimated_variable_bytes",
          &BatchPlannerBatchReport::estimated_variable_bytes)
      .def_readwrite(
          "estimated_non_workspace_variable_bytes",
          &BatchPlannerBatchReport::estimated_non_workspace_variable_bytes)
      .def_readwrite(
          "estimated_total_bytes",
          &BatchPlannerBatchReport::estimated_total_bytes)
      .def_readwrite("byte_budget", &BatchPlannerBatchReport::byte_budget)
      .def_readwrite(
          "estimated_exp_tmp_bytes",
          &BatchPlannerBatchReport::estimated_exp_tmp_bytes)
      .def_readwrite(
          "estimated_sm_tmp_bytes",
          &BatchPlannerBatchReport::estimated_sm_tmp_bytes)
      .def_readwrite(
          "estimated_exp_stored_bytes",
          &BatchPlannerBatchReport::estimated_exp_stored_bytes)
      .def_readwrite(
          "estimated_compressed_output_bound_bytes",
          &BatchPlannerBatchReport::estimated_compressed_output_bound_bytes)
      .def_readwrite(
          "estimated_aux_bytes",
          &BatchPlannerBatchReport::estimated_aux_bytes)
      .def_readwrite(
          "estimated_retained_output_bytes",
          &BatchPlannerBatchReport::estimated_retained_output_bytes)
      .def_readwrite(
          "estimated_retained_workspace_bytes",
          &BatchPlannerBatchReport::estimated_retained_workspace_bytes)
      .def_readwrite(
          "estimated_pack_phase_bytes",
          &BatchPlannerBatchReport::estimated_pack_phase_bytes)
      .def_readwrite(
          "estimated_compact_phase_bytes",
          &BatchPlannerBatchReport::estimated_compact_phase_bytes)
      .def_readwrite(
          "estimated_split_phase_bytes",
          &BatchPlannerBatchReport::estimated_split_phase_bytes)
      .def_readwrite(
          "estimated_codec_phase_bytes",
          &BatchPlannerBatchReport::estimated_codec_phase_bytes)
      .def_readwrite(
          "estimated_bound_source",
          &BatchPlannerBatchReport::estimated_bound_source)
      .def_readwrite(
          "actual_scratch_peak_bytes",
          &BatchPlannerBatchReport::actual_scratch_peak_bytes)
      .def_readwrite(
          "actual_scratch_total_allocated_bytes",
          &BatchPlannerBatchReport::actual_scratch_total_allocated_bytes)
      .def_readwrite(
          "actual_scratch_allocation_count",
          &BatchPlannerBatchReport::actual_scratch_allocation_count)
      .def_readwrite(
          "actual_scratch_free_count",
          &BatchPlannerBatchReport::actual_scratch_free_count)
      .def_readwrite(
          "actual_scratch_max_single_allocation_bytes",
          &BatchPlannerBatchReport::actual_scratch_max_single_allocation_bytes)
      .def_readwrite("input_storage_bytes", &BatchPlannerBatchReport::input_storage_bytes)
      .def_readwrite("exp_logical_bytes", &BatchPlannerBatchReport::exp_logical_bytes)
      .def_readwrite("sm_logical_bytes", &BatchPlannerBatchReport::sm_logical_bytes)
      .def_readwrite("exp_stored_bytes", &BatchPlannerBatchReport::exp_stored_bytes)
      .def_readwrite("split_ms", &BatchPlannerBatchReport::split_ms)
      .def_readwrite("compress_ms", &BatchPlannerBatchReport::compress_ms)
      .def_readwrite("decompress_ms", &BatchPlannerBatchReport::decompress_ms)
      .def_readwrite("merge_ms", &BatchPlannerBatchReport::merge_ms)
      .def_readwrite("total_ms", &BatchPlannerBatchReport::total_ms)
      .def_readwrite("from_oom_retry", &BatchPlannerBatchReport::from_oom_retry)
      .def_readwrite("retry_depth", &BatchPlannerBatchReport::retry_depth)
      .def_readwrite("task_indices", &BatchPlannerBatchReport::task_indices)
      .def_readwrite("tensor_indices", &BatchPlannerBatchReport::tensor_indices)
      .def_readwrite("tensor_names", &BatchPlannerBatchReport::tensor_names)
      .def_readwrite("layer_names", &BatchPlannerBatchReport::layer_names);

  py::class_<BatchPlannerReport>(m, "BatchPlannerReport")
      .def_readwrite("runtime_planning_ms", &BatchPlannerReport::runtime_planning_ms)
      .def_readwrite("resource_query_ms", &BatchPlannerReport::resource_query_ms)
      .def_readwrite("batch_estimate_evaluations", &BatchPlannerReport::batch_estimate_evaluations)
      .def_readwrite("host_available_bytes", &BatchPlannerReport::host_available_bytes)
      .def_readwrite("host_staging_budget_bytes", &BatchPlannerReport::host_staging_budget_bytes)
      .def_readwrite("planned_pinned_window_bytes", &BatchPlannerReport::planned_pinned_window_bytes)
      .def_readwrite("requested_pinned_window_bytes", &BatchPlannerReport::requested_pinned_window_bytes)
      .def_readwrite("effective_pinned_window_bytes", &BatchPlannerReport::effective_pinned_window_bytes)
      .def_readwrite("pinned_window_limit_reason", &BatchPlannerReport::pinned_window_limit_reason)
      .def_readwrite("input_slot_fallback_reason", &BatchPlannerReport::input_slot_fallback_reason)
      .def_readwrite("input_slot_count", &BatchPlannerReport::input_slot_count)
      .def_readwrite("input_slot_reuse_count", &BatchPlannerReport::input_slot_reuse_count)
      .def_readwrite("input_slot_growth_count", &BatchPlannerReport::input_slot_growth_count)
      .def_readwrite("input_slot_fallback_count", &BatchPlannerReport::input_slot_fallback_count)
      .def_readwrite("input_slot_capacities", &BatchPlannerReport::input_slot_capacities)
      .def_readwrite("pageable_fill_ms", &BatchPlannerReport::pageable_fill_ms)
      .def_readwrite("pinned_window_wait_ms", &BatchPlannerReport::pinned_window_wait_ms)
      .def_readwrite("lookahead_reserve_bytes", &BatchPlannerReport::lookahead_reserve_bytes)
      .def_readwrite("dma_async_engine_count", &BatchPlannerReport::dma_async_engine_count)
      .def_readwrite("host_cgroup_limited", &BatchPlannerReport::host_cgroup_limited)
      .def_readwrite("input_h2d_calls", &BatchPlannerReport::input_h2d_calls)
      .def_readwrite("input_h2d_bytes", &BatchPlannerReport::input_h2d_bytes)
      .def_readwrite("input_d2d_calls", &BatchPlannerReport::input_d2d_calls)
      .def_readwrite("input_d2d_bytes", &BatchPlannerReport::input_d2d_bytes)
      .def_readwrite("input_staging_padding_bytes", &BatchPlannerReport::input_staging_padding_bytes)
      .def_readwrite("pageable_staging_copy_bytes", &BatchPlannerReport::pageable_staging_copy_bytes)
      .def_readwrite("pinned_staging_allocation_count", &BatchPlannerReport::pinned_staging_allocation_count)
      .def_readwrite("pinned_staging_retry_count", &BatchPlannerReport::pinned_staging_retry_count)
      .def_readwrite("pinned_window_wait_count", &BatchPlannerReport::pinned_window_wait_count)
      .def_readwrite("prefetched_batch_count", &BatchPlannerReport::prefetched_batch_count)
      .def_readwrite("prefetch_deferred_count", &BatchPlannerReport::prefetch_deferred_count)
      .def_readwrite("pinned_staging_peak_bytes", &BatchPlannerReport::pinned_staging_peak_bytes)
      .def_readwrite("staging_peak_bytes", &BatchPlannerReport::staging_peak_bytes)
      .def_readwrite("output_d2h_bytes", &BatchPlannerReport::output_d2h_bytes)
      .def_readwrite("output_d2h_calls", &BatchPlannerReport::output_d2h_calls)
      .def_readwrite("output_staging_peak_bytes", &BatchPlannerReport::output_staging_peak_bytes)
      .def_readwrite("restore_progress_completions", &BatchPlannerReport::restore_progress_completions)
      .def_readwrite("restore_decode_lease_release_count", &BatchPlannerReport::restore_decode_lease_release_count)
      .def_readwrite("restore_merge_lease_release_count", &BatchPlannerReport::restore_merge_lease_release_count)
      .def_readwrite("adopted_payload_bytes", &BatchPlannerReport::adopted_payload_bytes)
      .def_readwrite("assembly_device_copy_bytes", &BatchPlannerReport::assembly_device_copy_bytes)
      .def_readwrite("staging_bytes_at_assembly", &BatchPlannerReport::staging_bytes_at_assembly)
      .def_readwrite("retired_session_bytes", &BatchPlannerReport::retired_session_bytes)
      .def_readwrite("retained_output_capacity_bytes", &BatchPlannerReport::retained_output_capacity_bytes)
      .def_readwrite("assembly_required_additional_bytes", &BatchPlannerReport::assembly_required_additional_bytes)
      .def_readwrite("memory_admission_replans", &BatchPlannerReport::memory_admission_replans)
      .def(py::init<>())
      .def_readwrite("enabled", &BatchPlannerReport::enabled)
      .def_readwrite("execution_mode", &BatchPlannerReport::execution_mode)
      .def_readwrite("task_count", &BatchPlannerReport::task_count)
      .def_readwrite("stream_count", &BatchPlannerReport::stream_count)
      .def_readwrite("max_rounds", &BatchPlannerReport::max_rounds)
      .def_readwrite(
          "resolved_byte_budget",
          &BatchPlannerReport::resolved_byte_budget)
      .def_readwrite("fixed_cost_bytes", &BatchPlannerReport::fixed_cost_bytes)
      .def_readwrite("budget_source", &BatchPlannerReport::budget_source)
      .def_readwrite("cuda_free_mem_bytes", &BatchPlannerReport::cuda_free_mem_bytes)
      .def_readwrite("cuda_total_mem_bytes", &BatchPlannerReport::cuda_total_mem_bytes)
      .def_readwrite(
          "batch_memory_fraction",
          &BatchPlannerReport::batch_memory_fraction)
      .def_readwrite(
          "batch_memory_fraction_scaled_bytes",
          &BatchPlannerReport::batch_memory_fraction_scaled_bytes)
      .def_readwrite("usable_memory_bytes", &BatchPlannerReport::usable_memory_bytes)
      .def_readwrite(
          "planned_batch_count",
          &BatchPlannerReport::planned_batch_count)
      .def_readwrite(
          "executed_batch_count",
          &BatchPlannerReport::executed_batch_count)
      .def_readwrite(
          "max_estimated_batch_bytes",
          &BatchPlannerReport::max_estimated_batch_bytes)
      .def_readwrite(
          "estimated_final_exp_payload_bytes",
          &BatchPlannerReport::estimated_final_exp_payload_bytes)
      .def_readwrite(
          "estimated_final_sm_payload_bytes",
          &BatchPlannerReport::estimated_final_sm_payload_bytes)
      .def_readwrite(
          "estimated_retained_exp_output_bytes",
          &BatchPlannerReport::estimated_retained_exp_output_bytes)
      .def_readwrite(
          "estimated_package_assembly_peak_bytes",
          &BatchPlannerReport::estimated_package_assembly_peak_bytes)
      .def_readwrite(
          "max_estimated_round_global_bytes",
          &BatchPlannerReport::max_estimated_round_global_bytes)
      .def_readwrite(
          "max_estimated_global_memory_bytes",
          &BatchPlannerReport::max_estimated_global_memory_bytes)
      .def_readwrite(
          "estimated_global_peak_exceeds_budget",
          &BatchPlannerReport::estimated_global_peak_exceeds_budget)
      .def_readwrite(
          "max_actual_scratch_peak_bytes",
          &BatchPlannerReport::max_actual_scratch_peak_bytes)
      .def_readwrite(
          "total_actual_scratch_allocated_bytes",
          &BatchPlannerReport::total_actual_scratch_allocated_bytes)
      .def_readwrite(
          "total_actual_scratch_allocation_count",
          &BatchPlannerReport::total_actual_scratch_allocation_count)
      .def_readwrite(
          "stream_planned_batch_counts",
          &BatchPlannerReport::stream_planned_batch_counts)
      .def_readwrite(
          "stream_planned_tensor_counts",
          &BatchPlannerReport::stream_planned_tensor_counts)
      .def_readwrite(
          "stream_planned_variable_bytes",
          &BatchPlannerReport::stream_planned_variable_bytes)
      .def_readwrite(
          "stream_planned_total_bytes",
          &BatchPlannerReport::stream_planned_total_bytes)
      .def_readwrite(
          "round_planned_active_stream_counts",
          &BatchPlannerReport::round_planned_active_stream_counts)
      .def_readwrite(
          "round_planned_variable_bytes",
          &BatchPlannerReport::round_planned_variable_bytes)
      .def_readwrite(
          "round_planned_total_bytes",
          &BatchPlannerReport::round_planned_total_bytes)
      .def_readwrite(
          "round_planned_retained_output_before_bytes",
          &BatchPlannerReport::round_planned_retained_output_before_bytes)
      .def_readwrite(
          "round_planned_retained_output_after_bytes",
          &BatchPlannerReport::round_planned_retained_output_after_bytes)
      .def_readwrite(
          "round_planned_retained_workspace_before_bytes",
          &BatchPlannerReport::round_planned_retained_workspace_before_bytes)
      .def_readwrite(
          "round_planned_retained_workspace_after_bytes",
          &BatchPlannerReport::round_planned_retained_workspace_after_bytes)
      .def_readwrite(
          "round_planned_global_bytes",
          &BatchPlannerReport::round_planned_global_bytes)
      .def_readwrite("oom_retry_count", &BatchPlannerReport::oom_retry_count)
      .def_readwrite(
          "oom_retry_split_count",
          &BatchPlannerReport::oom_retry_split_count)
      .def_readwrite(
          "oom_retry_max_depth",
          &BatchPlannerReport::oom_retry_max_depth)
      .def_readwrite(
          "split_merge_oom_retry_count",
          &BatchPlannerReport::split_merge_oom_retry_count)
      .def_readwrite(
          "split_merge_oom_retry_split_count",
          &BatchPlannerReport::split_merge_oom_retry_split_count)
      .def_readwrite(
          "split_merge_oom_retry_max_depth",
          &BatchPlannerReport::split_merge_oom_retry_max_depth)
      .def_readwrite("planned_batches", &BatchPlannerReport::planned_batches)
      .def_readwrite("executed_batches", &BatchPlannerReport::executed_batches);

  py::class_<LibraryRunReport>(m, "LibraryRunReport")
      .def(py::init<>())
      .def_readwrite("compression_mode", &LibraryRunReport::compression_mode)
      .def_readwrite("codec_data_types", &LibraryRunReport::codec_data_types)
      .def_readwrite("direct_byte_fallbacks", &LibraryRunReport::direct_byte_fallbacks)
      .def_readwrite("summary", &LibraryRunReport::summary)
      .def_readwrite("per_tensor", &LibraryRunReport::per_tensor)
      .def_readwrite("batch_planner", &LibraryRunReport::batch_planner)
      .def_readwrite("codec_runtime_info", &LibraryRunReport::codec_runtime_info);
}

} // namespace tlrc::python
