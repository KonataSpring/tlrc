#pragma once

#include "top/planner/plan_types.h"

namespace tensor_cucomp::top::planner {

void populate_split_summary_metrics(
    LibraryRunReport& report,
    const ReportOptions& report_opts,
    const InternalSplitCompressPlan& plan,
    const CompressionPackage& pkg,
    double total_ms);
void populate_decompress_summary_metrics(
    LibraryRunReport& report,
    const ReportOptions& report_opts,
    const InternalDecompressMergePlan& plan,
    double total_ms);

} // namespace tensor_cucomp::top::planner
