// Benchmarks Highway's key-value vqsort entry points (K32V32, K64V64) plus
// the plain u64 sort, on the same generators as
// crates/thermite-sort/examples/bench_kv.rs, so the numbers are comparable:
//
//   hwy u64 plain   <->  bench_kv "u64-plain" column (payload-free baseline)
//   hwy K32V32      <->  bench_kv "k32v32-packed" (identical u64 bit patterns:
//                        key in the high 32, index in the low 32)
//   hwy K64V64      <->  bench_kv "k64v64" (u64 key + u64 payload. Highway
//                        carries them interleaved in 128-bit blocks, thermite
//                        as two separate slices, same 16 B/record moved)
//
// See README.md for the MSVC trap. This prints VQSORT_ENABLED like bench_hwy.

#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <vector>

#include "hwy/base.h"  // K32V32 / K64V64
#include "hwy/contrib/sort/order.h"
#include "hwy/contrib/sort/vqsort.h"

#include "hwy/highway.h"
#include "hwy/contrib/sort/shared-inl.h"

static uint64_t xorshift(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

using Clock = std::chrono::steady_clock;

// One timed sort + canonical multiset/order verification, generic over the
// record type. `key_of` orders records, and `canon` gives the total order used
// for the multiset comparison (key, then payload).
template <typename T, typename Gen, typename KeyOf, typename Canon>
static void Bench(const char* name, size_t len, Gen make, KeyOf key_of, Canon canon) {
  constexpr int kRounds = 9;
  uint64_t s = 0x9E3779B97F4A7C15ull;
  std::vector<T> data(len);
  for (size_t i = 0; i < len; ++i) data[i] = make(s, i);

  std::vector<T> want = data;
  std::sort(want.begin(), want.end(), canon);

  double best = 1e300;
  for (int r = 0; r < kRounds; ++r) {
    std::vector<T> a = data;
    auto t0 = Clock::now();
    hwy::VQSort(a.data(), a.size(), hwy::SortAscending());
    double dt = std::chrono::duration<double>(Clock::now() - t0).count();
    if (dt < best) best = dt;

    for (size_t i = 0; i + 1 < a.size(); ++i) {
      if (key_of(a[i + 1]) < key_of(a[i])) {
        std::printf("  !! %s len=%zu: misordered at %zu\n", name, len, i);
        return;
      }
    }
    std::sort(a.begin(), a.end(), canon);
    for (size_t i = 0; i < a.size(); ++i) {
      if (canon(a[i], want[i]) || canon(want[i], a[i])) {
        std::printf("  !! %s len=%zu: multiset mismatch\n", name, len);
        return;
      }
    }
  }

  std::printf("%-22s n=%-9zu %8.1f M/s\n", name, len,
              static_cast<double>(len) / best / 1e6);
}

static void BenchU64(const char* name, size_t len, uint64_t mod) {
  Bench<uint64_t>(
      name, len,
      [mod](uint64_t& s, size_t) { return mod ? xorshift(s) % mod : xorshift(s); },
      [](uint64_t v) { return v; },
      [](uint64_t a, uint64_t b) { return a < b; });
}

static void BenchK32V32(const char* name, size_t len, uint64_t mod) {
  Bench<hwy::K32V32>(
      name, len,
      [mod](uint64_t& s, size_t i) {
        hwy::K32V32 kv;
        kv.key = static_cast<uint32_t>(mod ? xorshift(s) % mod : xorshift(s));
        kv.value = static_cast<uint32_t>(i);
        return kv;
      },
      [](const hwy::K32V32& v) { return v.key; },
      [](const hwy::K32V32& a, const hwy::K32V32& b) {
        return a.key != b.key ? a.key < b.key : a.value < b.value;
      });
}

template <typename Gen>
static void BenchK64V64(const char* name, size_t len, Gen key_gen) {
  Bench<hwy::K64V64>(
      name, len,
      [key_gen](uint64_t& s, size_t i) {
        hwy::K64V64 kv;
        kv.key = key_gen(s, i);
        kv.value = static_cast<uint64_t>(i);
        return kv;
      },
      [](const hwy::K64V64& v) { return v.key; },
      [](const hwy::K64V64& a, const hwy::K64V64& b) {
        return a.key != b.key ? a.key < b.key : a.value < b.value;
      });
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

  const size_t lens[] = {10000, 100000, 1000000, 10000000};
  for (size_t len : lens) BenchU64("u64-plain uniform", len, 0);
  std::printf("\n");
  for (size_t len : lens) BenchK32V32("k32v32 uniform", len, 0);
  BenchK32V32("k32v32 few-unique", 1000000, 32);
  std::printf("\n");
  for (size_t len : lens) {
    BenchK64V64("k64v64 uniform", len,
                [](uint64_t& s, size_t) { return xorshift(s); });
  }
  BenchK64V64("k64v64 few-unique", 1000000,
              [](uint64_t& s, size_t) { return xorshift(s) % 32; });
  BenchK64V64("k64v64 sorted", 1000000,
              [](uint64_t&, size_t i) { return static_cast<uint64_t>(i + 1); });
  BenchK64V64("k64v64 reverse", 1000000, [](uint64_t&, size_t i) {
    return static_cast<uint64_t>(1000000 - i);
  });
  return 0;
}
