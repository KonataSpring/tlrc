#include "tensor_nvcomp.h"
#include "common/common_internal.h"
#include "top/tensor_view_internal.h"

namespace tensor_nvcomp {

namespace top {

DecompressIntoTensorViewsResult decompress_into_tensor_views_device_only(
    const DecompressIntoTensorViewsRequest& req) {
  switch (req.scheduler_opts.execution_mode) {
    case ExecutionMode::SEQUENTIAL:
      return execution::execute_decompress_into_tensor_views_serial(req);
    case ExecutionMode::SINGLE_STREAM:
      return execution::execute_decompress_into_tensor_views_single_stream(req);
    case ExecutionMode::MULTI_STREAM:
      return execution::execute_decompress_into_tensor_views_multi_stream(req);
    default:
      common::throw_invalid("unknown execution mode in tensors_decompress_merge() tensor-view workflow");
  }
}

} // namespace top

DecompressIntoTensorViewsResult decompress_into_tensor_views_device_only(
    const DecompressIntoTensorViewsRequest& req) {
  return top::decompress_into_tensor_views_device_only(req);
}

} // namespace tensor_nvcomp
