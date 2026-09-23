#pragma once

#include "top/planner/plan_types.h"
#include "top/planner/execution_plan.h"

namespace bftc::top::planner {

LibraryRunReport make_empty_split_report(const ReportOptions&, const InternalSplitCompressPlan&);
LibraryRunReport make_empty_decompress_report(const ReportOptions&,
                                              const InternalDecompressMergePlan&);

void populate_split_summary_metrics(LibraryRunReport& report, const ReportOptions& report_opts,
                                    const InternalSplitCompressPlan& plan,
                                    const CompressionPackage& pkg, double total_ms);
void populate_decompress_summary_metrics(LibraryRunReport& report, const ReportOptions& report_opts,
                                         const InternalDecompressMergePlan& plan, double total_ms);

void record_execution_batch(LibraryRunReport*, const ExecutionPlan&, const BatchPlan&,
                            const nvcomp_codec::ScratchStats&,
                            const nvcomp_codec::BatchedCodecRetryStats&,
                            const std::vector<std::size_t>& actual_stored_bytes,
                            double finalize_sync_ms, double transform_ms, double codec_ms,
                            std::size_t round, BatchMemoryOperation operation);
void describe_representation_report(LibraryRunReport&, const CompressionPackageMeta&,
                                    const SchedulerOptions&);

void describe_execution_plan(LibraryRunReport&, const ExecutionPlan&, const SchedulerOptions&);
}  // namespace bftc::top::planner
