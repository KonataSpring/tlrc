#include "tlrc/tlrc.h"
#include "test_support.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

namespace {
using namespace tlrc;
using PayloadAllocationCuda = tlrc::test::CudaTest;

TEST_F(PayloadAllocationCuda, HostPinningAndExternalAllocatorPrecedence) {
  std::vector<std::uint16_t> values(33, 0x3f80);
  for (auto mode : {CompressionMode::NONE, CompressionMode::EXP, CompressionMode::SM,
                    CompressionMode::BOTH, CompressionMode::DIRECT}) {
    for (bool pinned : {false, true}) for (bool external : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "mode=" << static_cast<int>(mode)
          << " pinned=" << pinned << " external=" << external);
      EncodeRequest request;
      request.compression_mode = mode;
      request.output_location = MemoryLocation::HOST;
      request.scheduler_opts.pinned_host_outputs = pinned;
      request.tensors.push_back({values.data(), values.size() * sizeof(values[0]),
          TensorPrecision::BF16, make_contiguous_layout(values.size()), "bits", "", 0});
      std::size_t allocations = 0;
      if (external) {
        request.package_buffer_allocator = [&](PackagePayloadKind, std::size_t bytes, MemoryLocation location) {
          EXPECT_EQ(location, MemoryLocation::HOST);
          ++allocations;
          OwnedBuffer buffer;
          buffer.ptr = bytes ? std::malloc(bytes) : nullptr;
          if (bytes && !buffer.ptr) throw std::bad_alloc();
          buffer.bytes = bytes;
          buffer.location = MemoryLocation::HOST;
          buffer.ownership = BufferOwnership::EXTERNAL;
          buffer.owner = std::shared_ptr<void>(buffer.ptr, std::free);
          buffer.host_pinned = 0;
          return buffer;
        };
      }
      TlrPackageOwner owner(encode(request).package);
      for (const auto* field : {&owner->exp_payload, &owner->sm_payload}) {
        if (!field->bytes) continue;
        EXPECT_EQ(field->host_pinned != 0, pinned && !external);
        EXPECT_EQ(field->ownership, external ? BufferOwnership::EXTERNAL : BufferOwnership::LIBRARY);
        if (pinned && !external) {
          cudaPointerAttributes attributes{};
          tlrc::test::check_cuda(cudaPointerGetAttributes(&attributes, field->ptr));
          EXPECT_EQ(attributes.type, cudaMemoryTypeHost);
        }
      }
      if (external) EXPECT_GT(allocations, 0u);
      std::vector<std::uint16_t> restored(values.size());
      DecodeRequest decode_request;
      decode_request.package = owner.get();
      decode_request.outputs.push_back({restored.data(), restored.size() * sizeof(restored[0]),
          TensorPrecision::BF16, make_contiguous_layout(restored.size()), "bits", "", 0});
      decode(decode_request);
      EXPECT_EQ(restored, values);
    }
  }
  shutdown_workspace_pool();
}
} // namespace
