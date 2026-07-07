#include "nvcomp_codec.h"
#include "nvcomp_codec/common/codec_internal.h"

namespace tensor_cucomp::nvcomp_codec::high_level {

CodecResult compress_device_buffer_with_workspace_reuse(
    const uint8_t* d_input,
    std::size_t input_bytes,
    const CodecOptions& opts,
    cudaStream_t stream,
    int workspace_reuse,
    bool shrink_output);

CodecResult compress_device_buffer(
    const uint8_t* d_input,
    std::size_t input_bytes,
    const CodecOptions& opts,
    cudaStream_t stream) {
  return compress_device_buffer_with_workspace_reuse(d_input, input_bytes, opts, stream, 0);
}

namespace {

// Free the max-bound buffer that came from the pool or a fresh cudaMalloc.
// For reusable_output=true, the pool is stream-ordered so no host sync is
// needed. For false, we must wait for any in-flight reads (e.g., the D2D
// shrink copy below) to drain before cudaFree.
void free_compress_output_buffer(
    DeviceBuffer& buf,
    bool reusable_output,
    int device,
    cudaStream_t stream,
    bool require_sync_before_free) {
  if (buf.ptr == nullptr) {
    return;
  }
  if (reusable_output) {
    common::release_workspace_reuse_buffer(buf, device, stream);
  } else {
    if (require_sync_before_free) {
      check_cuda(
          cudaStreamSynchronize(stream),
          "shrink compressed buffer D2D sync failed");
    }
    cudaFree(buf.ptr);
    buf.ptr = nullptr;
    buf.bytes = 0;
  }
}

} // namespace

CodecResult compress_device_buffer_with_workspace_reuse(
    const uint8_t* d_input,
    std::size_t input_bytes,
    const CodecOptions& opts,
    cudaStream_t stream,
    int workspace_reuse,
    bool shrink_output) {
  if (input_bytes == 0) {
    return CodecResult{};
  }
  if (d_input == nullptr) {
    throw_invalid("compress_device_buffer requires non-null input when input_bytes > 0");
  }

  auto manager = make_manager(opts, stream);
  const auto comp_cfg = manager->configure_compression(input_bytes);

  CodecResult result;
  auto& out = result.compressed;
  const bool reusable_output = (workspace_reuse != 0);
  int device = -1;
  out.d_buffer.bytes = comp_cfg.max_compressed_buffer_size;
  if (reusable_output) {
    check_cuda(cudaGetDevice(&device), "cudaGetDevice failed while allocating reusable compressed buffer");
    out.d_buffer = common::acquire_workspace_reuse_buffer(device, out.d_buffer.bytes, stream);
  } else {
    check_cuda(cudaMalloc(&out.d_buffer.ptr, out.d_buffer.bytes),
               "cudaMalloc compressed buffer failed");
  }

  DeviceSizeValue raw_comp_size;
  size_t* comp_size_ptr = nullptr;
  try {
    if (opts.bitstream_mode == BitstreamKind::RAW) {
      raw_comp_size = DeviceSizeValue::allocate_empty();
      comp_size_ptr = raw_comp_size.get();
    }

    manager->compress(
        d_input,
        static_cast<uint8_t*>(out.d_buffer.ptr),
        comp_cfg,
        comp_size_ptr);
    check_cuda(cudaStreamSynchronize(stream), "compress stream sync failed");

    if (opts.bitstream_mode == BitstreamKind::RAW) {
      out.compressed_bytes = raw_comp_size.copy_to_host();
    } else {
      out.compressed_bytes = manager->get_compressed_output_size(
          static_cast<const uint8_t*>(out.d_buffer.ptr));
    }
  } catch (...) {
    free_compress_output_buffer(
        out.d_buffer, reusable_output, device, stream, /*require_sync=*/false);
    throw;
  }

  // Optionally shrink to the actual compressed size. This avoids holding the
  // max-bound buffer alive across many SEQUENTIAL iterations when the caller will
  // reassemble payloads later.
  if (shrink_output && out.compressed_bytes < out.d_buffer.bytes) {
    if (out.compressed_bytes == 0) {
      // Drop the buffer entirely.
      free_compress_output_buffer(
          out.d_buffer, reusable_output, device, stream, /*require_sync=*/false);
    } else {
      DeviceBuffer compact;
      compact.bytes = out.compressed_bytes;
      try {
        if (reusable_output) {
          compact = common::acquire_workspace_reuse_buffer(device, compact.bytes, stream);
        } else {
          check_cuda(
              cudaMalloc(&compact.ptr, compact.bytes),
              "cudaMalloc failed for shrunk compressed buffer");
        }
        check_cuda(
            cudaMemcpyAsync(
                compact.ptr,
                out.d_buffer.ptr,
                out.compressed_bytes,
                cudaMemcpyDeviceToDevice,
                stream),
            "cudaMemcpyAsync D2D failed for shrunk compressed buffer");
      } catch (...) {
        if (compact.ptr != nullptr) {
          if (reusable_output) {
            common::release_workspace_reuse_buffer(compact, device, stream);
          } else {
            cudaFree(compact.ptr);
          }
        }
        free_compress_output_buffer(
            out.d_buffer, reusable_output, device, stream, /*require_sync=*/false);
        throw;
      }
      // The pool's release records an event after the in-flight D2D, so the
      // source buffer is reusable only after the copy completes (no host sync
      // needed). The non-reusable path requires a sync before cudaFree.
      free_compress_output_buffer(
          out.d_buffer, reusable_output, device, stream, /*require_sync=*/!reusable_output);
      out.d_buffer = compact;
    }
  }

  if (reusable_output && out.d_buffer.ptr != nullptr) {
    common::register_workspace_reuse_buffer(out.d_buffer, device);
  }
  return result;
}

void free_compressed_buffer(CompressedBuffer& buf) {
  if (buf.d_buffer.ptr) {
    if (!common::try_release_workspace_reuse_buffer(buf.d_buffer)) {
      cudaFree(buf.d_buffer.ptr);
      buf.d_buffer.ptr = nullptr;
      buf.d_buffer.bytes = 0;
    }
  }
  buf.compressed_bytes = 0;
  buf.low_level_subchunk_compressed_sizes.clear();
}

void free_codec_result(CodecResult& result) {
  tensor_cucomp::nvcomp_codec::high_level::free_compressed_buffer(result.compressed);
}

} // namespace tensor_cucomp::nvcomp_codec::high_level

namespace tensor_cucomp {

CodecResult compress_device_buffer(
    const uint8_t* d_input,
    std::size_t input_bytes,
    const CodecOptions& opts,
    cudaStream_t stream) {
  return nvcomp_codec::high_level::compress_device_buffer(
      d_input,
      input_bytes,
      opts,
      stream);
}

CodecResult compress_device_buffer_with_workspace_reuse(
    const uint8_t* d_input,
    std::size_t input_bytes,
    const CodecOptions& opts,
    cudaStream_t stream,
    int workspace_reuse,
    bool shrink_output) {
  return nvcomp_codec::high_level::compress_device_buffer_with_workspace_reuse(
      d_input,
      input_bytes,
      opts,
      stream,
      workspace_reuse,
      shrink_output);
}

void free_compressed_buffer(CompressedBuffer& buf) {
  nvcomp_codec::high_level::free_compressed_buffer(buf);
}

void free_codec_result(CodecResult& result) {
  nvcomp_codec::high_level::free_codec_result(result);
}

} // namespace tensor_cucomp
