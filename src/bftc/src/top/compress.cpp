#include "bftc/bftc.h"
#include "common/common_internal.h"
#include "top/tensor_view_internal.h"
#include "top/execution/representation.h"

namespace bftc {

namespace top {

CompressTensorViewsResult compress_tensor_views_device_only(
    const CompressTensorViewsRequest& req) {
  if (req.compression_mode != CompressionMode::EXP) return execution::compress_representation(req);
  switch (req.scheduler_opts.execution_mode) {
    case ExecutionMode::SEQUENTIAL:
      return execution::execute_compress_tensor_views_serial(req);
    case ExecutionMode::SINGLE_STREAM:
      return execution::execute_compress_tensor_views_single_stream(req);
    case ExecutionMode::MULTI_STREAM:
      return execution::execute_compress_tensor_views_multi_stream(req);
    default:
      common::throw_invalid("unknown execution mode in tensors_split_compress() tensor-view workflow");
  }
}

} // namespace top

CompressTensorViewsResult compress_tensor_views_device_only(
    const CompressTensorViewsRequest& req) {
  return top::compress_tensor_views_device_only(req);
}

} // namespace bftc
