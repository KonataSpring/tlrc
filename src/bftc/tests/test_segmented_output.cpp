#include "bftc/bftc.h"
#include "common/memory.h"
#include <iostream>
#include <vector>

using namespace bftc;
namespace {
bool fail_payload = false;
int submitted = 0;
cudaEvent_t first_copy = nullptr;
std::vector<const void*> raw_sources;
}
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                                             cudaMemcpyKind kind, cudaStream_t stream) {
  if (kind == cudaMemcpyDeviceToHost && bytes == 257 * 3) raw_sources.push_back(src);
  if (fail_payload && kind == cudaMemcpyDeviceToHost) {
    if (++submitted == 2) return cudaErrorInvalidValue;
    const auto status = __real_cudaMemcpyAsync(dst, src, bytes, kind, stream);
    if (status != cudaSuccess) return status;
    return cudaEventRecord(first_copy, stream);
  }
  return __real_cudaMemcpyAsync(dst, src, bytes, kind, stream);
}
int main() {
  try {
    std::vector<std::uint32_t> source(257, 0x7fa51234), restored(source.size());
    common::DeviceBufferOwner gpu(source.size() * sizeof(std::uint32_t));
    common::check_cuda(cudaMemcpy(gpu.ptr, source.data(), gpu.bytes, cudaMemcpyHostToDevice), "source");
    common::check_cuda(cudaEventCreateWithFlags(&first_copy, cudaEventDisableTiming), "first copy event");
    CompressTensorViewsRequest request;
    request.output_location = MemoryLocation::HOST;
    request.scheduler_opts.workspace_reuse = 1;
    TensorInputView input;
    input.ptr = gpu.ptr;
    input.storage_byte_size = gpu.bytes;
    input.precision = TensorPrecision::FP32;
    input.layout = make_contiguous_layout(source.size());
    input.name = "input";
    request.tensors.push_back(input);
    std::vector<std::uint8_t> exp, sm;
    bool inject = true;
    const auto allocate = [&](const CompressionPackageMeta& meta) {
      exp.resize(meta.exp_payload_bytes);
      sm.resize(meta.sm_payload_bytes);
      PayloadDestinations out;
      PayloadSegment a, b;
      a.buffer.ptr = exp.data(); a.buffer.bytes = exp.size();
      b.buffer.ptr = sm.data(); b.buffer.bytes = sm.size();
      out.exp_segments.push_back(a); out.sm_segments.push_back(b);
      fail_payload = inject;
      return out;
    };
    bool failed = false;
    try { tensors_split_compress_to_segments(request, allocate); }
    catch (const std::runtime_error&) { failed = true; }
    fail_payload = false;
    if (!failed || submitted != 2) throw std::runtime_error("partial payload failure was not injected");
    common::check_cuda(cudaEventQuery(first_copy), "submitted destination write drained before error");
    inject = false;
    const auto encoded = tensors_split_compress_to_segments(request, allocate);
    if (raw_sources.size() != 2 || raw_sources[0] != raw_sources[1])
      throw std::runtime_error("RAW temporary was not safely reused after failed D2H");
    auto destination = allocate(encoded.meta);
    DecompressIntoTensorViewsRequest decode;
    decode.package.meta = encoded.meta;
    decode.exp_segments = destination.exp_segments;
    decode.sm_segments = destination.sm_segments;
    TensorOutputView output;
    output.ptr = restored.data(); output.storage_byte_size = gpu.bytes;
    output.precision = input.precision; output.layout = input.layout; output.name = input.name;
    decode.outputs.push_back(output);
    tensors_decompress_merge(decode);
    if (restored != source) throw std::runtime_error("restore after D2H failure differs");
    if (common::get_workspace_reuse_pool_stats(0).live_bytes)
      throw std::runtime_error("segmented operations retained live workspace owners");
    common::check_cuda(cudaEventDestroy(first_copy), "destroy copy event");
    std::cout << "Segmented D2H failure drain and subsequent recovery passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
