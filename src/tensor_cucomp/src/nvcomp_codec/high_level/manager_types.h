#pragma once

// nvCOMP high-level manager types are intentionally isolated here so common
// batched-codec headers do not leak high-level-interface-only symbols into
// LOW_LEVEL code.
#include <nvcomp/nvcompManager.hpp>
