// Drives the signature parser + contiguity check over the shipped
// kernels. Exits non-zero on the first failed assertion.
#include "args.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

static int failures = 0;

#define CHECK(cond, msg)                                                  \
  do {                                                                    \
    if (!(cond)) { ++failures; std::printf("FAIL %s\n", msg); }           \
  } while (0)

static std::string slurp(const char* path) {
  std::ifstream f(path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int main() {
  KernelSig reduce = parse_kernel_sig(slurp("kernels/reduce.metal"));
  CHECK(reduce.name == "reduce_tile", "reduce kernel name");
  CHECK(reduce.args.size() == 4, "reduce arg count");
  CHECK(buffer_indices(reduce) == (std::vector<int>{0, 1, 2}),
        "reduce buffer indices");
  CHECK(reduce.args[0].addr_space == "device", "reduce arg0 device space");
  CHECK(reduce.args[2].addr_space == "constant", "reduce arg2 constant space");

  KernelSig tile = parse_kernel_sig(slurp("kernels/tile.metal"));
  CHECK(tile.name == "tile_scale", "tile kernel name");
  CHECK(buffer_indices(tile) == (std::vector<int>{0, 1, 2}),
        "tile buffer indices");

  CHECK(check_contiguous({0, 1, 2}), "contiguous 0..2 accepted");
  CHECK(!check_contiguous({0, 2}), "gap 0,2 rejected");
  CHECK(!check_contiguous({1, 2, 3}), "1-based table rejected");

  if (failures == 0) std::printf("all checks passed\n");
  return failures;
}
