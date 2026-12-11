// Pass-counting harness: sorts ONE array with VQSORT_PRINT=1 so Recurse logs
// every level's length to stderr, and summing them gives keys-through-Recurse,
// comparable to thermite's `stats::KEYS_PARTITIONED` (examples/counts).
//
// Must be compiled together with the vqsort TUs and -DVQSORT_PRINT=1. The
// define lives in vqsort-inl.h, so the prebuilt hwy_contrib.lib (built
// without it) would not log. Generators match examples/counts.rs exactly:
// same xorshift, same seed, few-unique = % 16.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "hwy/contrib/sort/order.h"
#include "hwy/contrib/sort/vqsort.h"

static uint64_t xorshift(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

int main(int argc, char** argv) {
  const size_t n = 1000000;
  const bool few = argc > 1 && std::strcmp(argv[1], "few") == 0;
  uint64_t s = 0x9E3779B97F4A7C15ull;
  std::vector<int32_t> v(n);
  for (size_t i = 0; i < n; ++i) {
    uint64_t x = xorshift(s);
    v[i] = static_cast<int32_t>(few ? (x % 16) : x);
  }
  std::fprintf(stderr, "### case=%s n=%zu\n", few ? "few-unique-16" : "random", n);
  hwy::VQSort(v.data(), v.size(), hwy::SortAscending());
  for (size_t i = 1; i < n; ++i) {
    if (v[i - 1] > v[i]) {
      std::fprintf(stderr, "### NOT SORTED\n");
      return 1;
    }
  }
  std::fprintf(stderr, "### done\n");
  return 0;
}
