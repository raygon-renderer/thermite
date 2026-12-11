# Benchmarking against Highway's real vqsort

`bench_hwy.cc` runs Highway's `hwy::VQSort` on the same cases and the same
generators as `crates/thermite-sort/examples/bench.rs`, so the numbers are
directly comparable. Both end up on AVX2 on this machine (znver3 has no
AVX-512), so it is a like-for-like 256-bit comparison.

## The MSVC trap (read this before trusting any number)

Highway **disables vqsort entirely on MSVC optimized builds**. From
`hwy/contrib/sort/shared-inl.h`:

```c
#if (HWY_COMPILER_MSVC && !HWY_IS_DEBUG_BUILD) || ...
#define VQSORT_COMPILER_COMPATIBLE 0
...
#if (HWY_TARGET == HWY_SCALAR) || !VQSORT_COMPILER_COMPATIBLE || ...
#define VQSORT_ENABLED 0
```

The fallback is **HeapSort**, not `std::sort`, and `hwy::VQSort` still compiles
and still returns sorted output, just ~35x slower. The reason is a build
timeout, not a correctness problem. Measured here, i32, n = 1M:

| build | `VQSORT_ENABLED` | throughput |
|---|---|---|
| clang-cl, `/O2 /DNDEBUG` | 1 | **254.9 M/s** |
| cl.exe, `/O2 /DNDEBUG` | 0 | **7.2 M/s** (heapsort) |
| cl.exe, `/O2` without `/DNDEBUG` | 1 | 135.1 M/s |

Note the third row: omitting `NDEBUG` makes Highway believe it is a debug build,
which *re-enables* vqsort. So a hand-rolled `cl /O2` command can measure real
vqsort while a proper CMake `Release` build of the same source measures heapsort.
`bench_hwy.cc` prints `VQSORT_ENABLED` at startup so this can never be mistaken.

**Use clang-cl.** It has the MSVC ABI, so it links against the same runtime, but
Highway sees `HWY_COMPILER_CLANG` and keeps vqsort.

## Build and run

From the repo root, in a VS developer shell (PowerShell):

```powershell
$vs = "C:\Program Files\Microsoft Visual Studio\2022\Community"
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'

cmake -S reference/highway -B build/hwy-clang -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER="C:/Program Files/LLVM/bin/clang-cl.exe" `
  -DCMAKE_CXX_COMPILER="C:/Program Files/LLVM/bin/clang-cl.exe" `
  -DHWY_ENABLE_TESTS=OFF -DHWY_ENABLE_EXAMPLES=OFF -DHWY_ENABLE_INSTALL=OFF `
  -DHWY_ENABLE_CONTRIB=ON -DBUILD_SHARED_LIBS=OFF
cmake --build build/hwy-clang --target hwy hwy_contrib

clang-cl /std:c++17 /O2 /DNDEBUG /MD /EHsc /nologo /I reference\highway `
  crates\thermite-sort\bench-hwy\bench_hwy.cc `
  build\hwy-clang\hwy_contrib.lib build\hwy-clang\hwy.lib `
  /Fe:build\bench_hwy.exe /Fo:build\
.\build\bench_hwy.exe
```

Then the Rust side for comparison:

```
cargo run -p thermite-sort --release --features std --example bench
```

## Key-value comparison

`bench_hwy_kv.cc` covers the KV entry points (plain `u64`, `K32V32`,
`K64V64`) against `examples/bench_kv`, with rows documented in both
files' headers. Build it the same way with `bench_hwy_kv.cc` /
`/Fe:build\bench_hwy_kv.exe`, and run the pair interleaved:

```
cargo run -p thermite-sort --release --features std --example bench_kv
.\build\bench_hwy_kv.exe
```

Two build gotchas hit on the way: `/MD` is required (Highway's CMake build uses
the dynamic runtime, and mismatching it is a `/failifmismatch` link error), and
`hwy_contrib` fails to build under cl.exe on an unrelated `contrib/hash`
header. Compile `vqsort.cc`, `vqsort_i32a.cc` and `vqsort_have.cc` directly if
an MSVC build is needed.
