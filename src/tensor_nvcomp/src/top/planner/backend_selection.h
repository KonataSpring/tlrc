#pragma once

#include "nvcomp_codec/common/batched_options.h"
#include "top/planner/batch_memory_planner.h"

namespace tensor_nvcomp::top::planner {

inline nvcomp_codec::BatchedCodecOptions make_planner_batched_opts(
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts) {
  nvcomp_codec::BatchedCodecOptions out;
  out.codec_opts = codec_opts;
  out.backend = scheduler_opts.batched_codec_backend;
  out.workspace_reuse = scheduler_opts.workspace_reuse;
  return out;
}

inline bool planner_uses_low_level_backend(
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts) {
  const nvcomp_codec::BatchedCodecOptions batched_opts =
      make_planner_batched_opts(codec_opts, scheduler_opts);
  return nvcomp_codec::resolve_batched_codec_backend_checked(batched_opts) ==
         BatchedCodecBackend::LOW_LEVEL;
}

} // namespace tensor_nvcomp::top::planner
