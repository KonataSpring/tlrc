#include "top/planner/input_staging_layout.h"

namespace bftc::top::planner {
std::vector<InputTransferWindow> plan_input_windows(
    const std::vector<std::size_t>& sizes, std::size_t capacity) {
  if (!capacity) common::throw_invalid("input transfer window must be nonzero");
  std::vector<InputTransferWindow> windows;
  InputTransferWindow pending;
  const auto flush = [&] {
    if (pending.bytes) windows.push_back(std::move(pending));
    pending = {};
  };
  std::size_t destination = 0;
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    const auto bytes = sizes[i];
    if (!bytes) continue;
    if (bytes >= capacity) {
      flush();
      for (std::size_t offset = 0; offset < bytes;) {
        const auto count = std::min(capacity, bytes - offset);
        windows.push_back({common::checked_add(destination, offset, "transfer destination"),
                           count, {{i, offset, 0, count}}});
        offset += count;
      }
    } else {
      if (pending.bytes && destination - pending.destination_offset > capacity - bytes) flush();
      if (!pending.bytes) pending.destination_offset = destination;
      const auto offset = destination - pending.destination_offset;
      pending.pieces.push_back({i, 0, offset, bytes});
      pending.bytes = offset + bytes;
    }
    destination = common::checked_add(destination, input_staging_bytes(bytes), "input layout");
  }
  flush();
  return windows;
}
}  // namespace bftc::top::planner
