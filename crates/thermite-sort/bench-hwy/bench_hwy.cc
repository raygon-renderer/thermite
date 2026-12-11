// Benchmarks Highway's real vqsort on the same cases as
// crates/thermite-sort/examples/bench.rs, so the numbers are comparable.
//
// IMPORTANT: Highway disables vqsort entirely on MSVC optimized builds --
// shared-inl.h has `#if (HWY_COMPILER_MSVC && !HWY_IS_DEBUG_BUILD) ... define
// VQSORT_ENABLED 0`, and the fallback is HeapSort, not std::sort. A Release
// build with cl.exe therefore silently benchmarks heapsort. This file prints
// which one it is compiling, so the number can never be mistaken.

#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <vector>

#include "hwy/contrib/sort/order.h"
#include "hwy/contrib/sort/vqsort.h"

// Reach VQSORT_ENABLED for reporting. shared-inl.h is a per-target header, but
// the macro only depends on compiler/arch, so a single include is enough here.
#include "hwy/highway.h"
#include "hwy/contrib/sort/shared-inl.h"

static uint64_t xorshift(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

using Clock = std::chrono::steady_clock;

template <typename Gen>
static void Bench(const char* name, size_t len, Gen make) {
  constexpr int kRounds = 9;
  uint64_t s = 0x9E3779B97F4A7C15ull;
  std::vector<int32_t> data(len);
  for (size_t i = 0; i < len; ++i) data[i] = make(s, i);

  double best_vq = 1e300, best_std = 1e300;

  for (int r = 0; r < kRounds; ++r) {
    std::vector<int32_t> a = data;
    auto t0 = Clock::now();
    hwy::VQSort(a.data(), a.size(), hwy::SortAscending());
    double dt = std::chrono::duration<double>(Clock::now() - t0).count();
    if (dt < best_vq) best_vq = dt;

    std::vector<int32_t> b = data;
    auto t1 = Clock::now();
    std::sort(b.begin(), b.end());
    double dt2 = std::chrono::duration<double>(Clock::now() - t1).count();
    if (dt2 < best_std) best_std = dt2;

    if (a != b) {
      std::printf("  !! %s len=%zu: vqsort disagrees with std::sort\n", name, len);
      return;
    }
  }

  const double mps_vq = static_cast<double>(len) / best_vq / 1e6;
  const double mps_std = static_cast<double>(len) / best_std / 1e6;
  std::printf("%-14s n=%-9zu vqsort %8.1f M/s   std::sort %8.1f M/s   %5.2fx\n",
              name, len, mps_vq, mps_std, best_std / best_vq);
}

int main() {
#if VQSORT_ENABLED
  std::printf("VQSORT_ENABLED = 1  (measuring real vqsort)\n");
#else
  std::printf(
      "VQSORT_ENABLED = 0  ** FALLING BACK TO HEAPSORT -- THESE NUMBERS ARE "
      "NOT VQSORT **\n");
#endif
  std::printf("compiler: %s\n\n",
#if HWY_COMPILER_CLANG
              "clang/clang-cl"
#elif HWY_COMPILER_MSVC
              "MSVC cl.exe"
#else
              "other"
#endif
  );

  const size_t lens[] = {1000, 10000, 100000, 1000000, 10000000};
  for (size_t len : lens) {
    Bench("uniform", len, [](uint64_t& s, size_t) {
      return static_cast<int32_t>(xorshift(s));
    });
  }
  std::printf("\n");
  for (size_t len : {size_t(100000), size_t(1000000)}) {
    Bench("few-unique", len, [](uint64_t& s, size_t) {
      return static_cast<int32_t>(xorshift(s) % 32);
    });
    Bench("sorted", len,
          [](uint64_t&, size_t i) { return static_cast<int32_t>(i + 1); });

    // Same three shapes as bench.rs, so every row is comparable.
    Bench("reverse-sorted", len, [len](uint64_t&, size_t i) {
      return static_cast<int32_t>(len - 1 - i);
    });

    // Ascending with ~1% of positions replaced by a random value: nearly
    // ordered, but enough to defeat a run detector.
    Bench("almost-sorted", len, [len](uint64_t& s, size_t i) {
      int32_t v = static_cast<int32_t>(i + 1);
      if (xorshift(s) % 100 == 0) v = static_cast<int32_t>(xorshift(s) % len);
      return v;
    });
  }
  return 0;
}
