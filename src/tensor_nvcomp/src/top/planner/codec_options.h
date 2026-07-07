#pragma once

#include "common/common_internal.h"
#include "nvcomp_codec/common/batched_internal.h"

namespace tensor_nvcomp::top::planner {

inline bool effective_use_default_stream(const SchedulerOptions& sched, const SplitMergeOptions& split_merge) {
  return (sched.use_default_stream != 0) || (split_merge.use_default_stream != 0);
}

inline CodecOptions codec_opts_for_exp_part(const CodecOptions& base) {
  CodecOptions out = base;
  out.data_type = DataType::CHAR;
  return out;
}

inline nvcomp_codec::BatchedCodecOptions batched_codec_opts_for_exp_part(
    const CodecOptions& base,
    const SchedulerOptions& sched) {
  nvcomp_codec::BatchedCodecOptions out;
  out.codec_opts = codec_opts_for_exp_part(base);
  out.backend = sched.batched_codec_backend;
  out.workspace_reuse = sched.workspace_reuse;
  return out;
}

} // namespace tensor_nvcomp::top::planner
