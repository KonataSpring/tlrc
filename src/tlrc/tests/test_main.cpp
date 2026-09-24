#include "test_support.h"
#include <cstring>
#include <iostream>

namespace tlrc::test { bool require_cuda = false; }
namespace {
class CudaSelection : public testing::EmptyTestEventListener {
 public:
  int count = 0;
  void OnTestStart(const testing::TestInfo& info) override {
    if (std::strstr(info.test_suite_name(), "Cuda")) ++count;
  }
};
}

int main(int argc, char** argv) {
  for (int i = 1; i < argc;) {
    if (std::strcmp(argv[i], "--require-cuda") == 0) {
      tlrc::test::require_cuda = true;
      for (int j = i; j + 1 < argc; ++j) argv[j] = argv[j + 1];
      argv[--argc] = nullptr;
    } else ++i;
  }
  testing::InitGoogleTest(&argc, argv);
  auto* selected = new CudaSelection;
  testing::UnitTest::GetInstance()->listeners().Append(selected);
  const auto result = RUN_ALL_TESTS();
  if (tlrc::test::require_cuda && !GTEST_FLAG_GET(list_tests) && selected->count == 0) {
    std::cerr << "--require-cuda selected no CUDA tests\n";
    return 2;
  }
  return result;
}
