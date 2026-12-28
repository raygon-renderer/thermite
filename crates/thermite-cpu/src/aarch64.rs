//! aarch64 machine facts.
//!
//! The identification registers are EL1 (`ID_AA64*`, `CCSIDR_EL1`, `MIDR_EL1`),
//! so unlike x86 there is no user-space instruction that describes the machine.
//! Three tiers, in the order this module tries them:
//!
//! 1. **`CTR_EL0`** -- genuinely readable at EL0 on every aarch64, OS or not.
//!    Gives the cache *line* size and the writeback granule. This is all
//!    `no_std` gets.
//! 2. **macOS `sysctl`** -- Apple silicon reports per-perflevel cache sizes and
//!    P/E core counts, the richest of any platform here.
//! 3. **Linux / Android sysfs** (`std` only) -- `cache/index*` for geometry,
//!    `topology/` for SMT, `cpu_capacity` for the big.LITTLE split.
//!
//! Cache *sizes* are unreachable without 2 or 3: `CCSIDR_EL1` traps to EL1.
//!
//! # Mobile
//!
//! Both mobile platforms are hybrid, and they are *not* equally forthcoming:
//!
//! * **iOS** rides the same `target_vendor = "apple"` sysctl path as macOS, so
//!   it reports caches and the P/E core counts. What it will not tell you is
//!   which core the calling thread is on -- Apple's model is that you express
//!   intent with a QoS class and the scheduler places the work.
//! * **Android** is far more restricted. `untrusted_app` cannot read most of
//!   `/sys`, so the sysfs path frequently yields nothing.
//!
//! Deliberately *not* attempted: reading `MIDR_EL1` with a bare `mrs` to
//! identify the current core. Linux does emulate that access, but by **trapping
//! a SIGILL** -- so it costs a trap per read, and on any kernel without the
//! emulation it does not return a wrong answer, it kills the process. The
//! sysfs mirror (`regs/identification/midr_el1`) is the safe way to the same
//! data, and it is subject to the same SELinux limits as everything else here.

use super::CpuInfo;

/// `CTR_EL0`: cache type register, readable at EL0 by default.
///
/// Line/granule fields are `log2` of a count of **words** (4 bytes), so each
/// decodes as `4 << field`.
#[inline]
fn ctr_el0() -> u64 {
    let value: u64;
    // SAFETY: unprivileged read of an ID register. `pure`+`nomem` are accurate:
    // it touches no memory and never changes, so the compiler may hoist or CSE it.
    unsafe {
        core::arch::asm!("mrs {}, ctr_el0", out(reg) value, options(nostack, nomem, preserves_flags, pure));
    }
    value
}

pub fn detect() -> CpuInfo {
    let mut info = CpuInfo::UNKNOWN;

    // --- tier 1: what the hardware will tell EL0 directly ----------------
    let ctr = ctr_el0();

    // DminLine [19:16]: smallest data cache line, in log2(words).
    info.line_size = Some(4 << ((ctr >> 16) & 0xf));

    // CWG [27:24]: cache writeback granule -- the span two cores contend over,
    // so this and not the line size is the right false-sharing padding. Zero
    // means "not specified", in which case the architecture says to assume the
    // maximum (2048), which is useless as padding, so report nothing instead.
    let cwg = (ctr >> 24) & 0xf;
    info.writeback_granule = (cwg != 0).then(|| 4u32 << cwg);

    // --- tiers 2 and 3: everything that needs the OS ---------------------
    #[cfg(target_vendor = "apple")]
    apple::fill(&mut info);

    #[cfg(all(any(target_os = "linux", target_os = "android"), feature = "std"))]
    linux::fill(&mut info);

    #[cfg(feature = "std")]
    if info.topology.logical_cores.is_none() {
        info.topology.logical_cores = std::thread::available_parallelism()
            .ok()
            .and_then(|n| u16::try_from(n.get()).ok());
    }

    info
}

/// macOS / iOS, including Apple silicon.
///
/// `sysctlbyname` lives in libSystem, so this needs neither `std` nor a `libc`
/// dependency. It does need libSystem to actually be linked, which is *not*
/// automatic: a `no_std` crate graph makes rustc pass `-nodefaultlibs`, and then
/// nothing pulls it in. Hence the explicit `#[link]` below rather than relying on
/// the platform default.
#[cfg(target_vendor = "apple")]
mod apple {
    use crate::{CacheInfo, CacheKind, CpuInfo};
    use core::ffi::{c_char, c_int, c_void};

    #[link(name = "System")]
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    /// Read an integer sysctl by name. `name` must be NUL-terminated.
    ///
    /// Keys are a mix of 32- and 64-bit; asking for 8 bytes and letting the
    /// kernel report back a smaller length handles both, since the buffer is
    /// zeroed and Apple targets are little-endian.
    fn sysctl(name: &[u8]) -> Option<u64> {
        debug_assert_eq!(name.last(), Some(&0), "sysctl name must be NUL-terminated");

        let mut value = 0u64;
        let mut len = size_of::<u64>();

        // SAFETY: `name` is NUL-terminated, and the out-buffer/length pair
        // describes `value` exactly. The kernel writes at most `len` bytes.
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr().cast::<c_char>(),
                (&raw mut value).cast::<c_void>(),
                &raw mut len,
                core::ptr::null_mut(),
                0,
            )
        };

        // A missing key (e.g. `hw.l3cachesize` on Apple silicon) returns -1.
        (rc == 0 && value != 0).then_some(value)
    }

    fn cache(size: Option<u64>, line: Option<u32>, kind: CacheKind) -> Option<CacheInfo> {
        Some(CacheInfo {
            size: u32::try_from(size?).ok()?,
            line_size: line,
            associativity: None, // not exposed by sysctl
            shared_by: None,
            kind,
        })
    }

    /// False-sharing padding: the register's granule, but never less than one line.
    fn padding_granule(reported: Option<u32>, line: u32) -> u32 {
        match reported {
            Some(granule) if granule > line => granule,
            _ => line,
        }
    }

    pub fn fill(info: &mut CpuInfo) {
        // Prefer `hw.cachelinesize` over CTR_EL0: on Apple silicon the register
        // reports 64 while the actual line -- and what every Apple tool, and
        // `hw.cachelinesize`, reports -- is 128.
        if let Some(line) = sysctl(b"hw.cachelinesize\0").and_then(|v| u32::try_from(v).ok()) {
            info.line_size = Some(line);
            info.writeback_granule = Some(padding_granule(info.writeback_granule, line));
        }
        let line = info.line_size;

        // `perflevel0` is the performance cluster. The flat keys can describe the
        // efficiency cores on a hybrid part, so they are only the fallback for
        // systems without the per-level keys.
        let size_of_level = |level: &[u8], flat: &[u8]| sysctl(level).or_else(|| sysctl(flat));

        info.l1d = cache(
            size_of_level(b"hw.perflevel0.l1dcachesize\0", b"hw.l1dcachesize\0"),
            line,
            CacheKind::Data,
        );
        info.l1i = cache(
            size_of_level(b"hw.perflevel0.l1icachesize\0", b"hw.l1icachesize\0"),
            line,
            CacheKind::Instruction,
        );
        info.l2 = cache(
            size_of_level(b"hw.perflevel0.l2cachesize\0", b"hw.l2cachesize\0"),
            line,
            CacheKind::Unified,
        );
        // Absent on Apple silicon: the M-series system level cache is not a CPU
        // cache and is deliberately not reported as an L3.
        info.l3 = cache(sysctl(b"hw.l3cachesize\0"), line, CacheKind::Unified);

        let u16_of = |key: &[u8]| sysctl(key).and_then(|v| u16::try_from(v).ok());

        info.topology.logical_cores = u16_of(b"hw.logicalcpu\0");
        info.topology.physical_cores = u16_of(b"hw.physicalcpu\0");

        if let (Some(logical), Some(physical)) = (info.topology.logical_cores, info.topology.physical_cores)
            && physical > 0
        {
            info.topology.threads_per_core = Some(logical / physical);
        }

        // Apple silicon: perflevel0 is the fastest cluster (P), perflevel1 the
        // efficiency cluster (E). An Intel Mac reports a single perflevel.
        if sysctl(b"hw.nperflevels\0").unwrap_or(1) > 1 {
            info.hybrid = true;
            info.topology.performance_cores = u16_of(b"hw.perflevel0.logicalcpu\0");
            info.topology.efficiency_cores = u16_of(b"hw.perflevel1.logicalcpu\0");
        }
    }
}

/// Linux **and Android**, via sysfs. Needs `std` for the filesystem.
///
/// Android is a separate `target_os` in Rust, not a flavour of `linux`, so it
/// has to be named explicitly or it silently gets nothing.
///
/// Every read fails soft, which matters more here than on desktop Linux: an
/// Android app runs in the `untrusted_app` SELinux domain, where most of
/// `/sys` is denied outright. Expect `None` in a sandboxed app and real values
/// from a native binary, a system app, or `adb shell`.
#[cfg(all(any(target_os = "linux", target_os = "android"), feature = "std"))]
mod linux {
    use crate::{CacheInfo, CacheKind, CpuInfo};

    fn read(path: &str) -> Option<std::string::String> {
        std::fs::read_to_string(path).ok().map(|s| s.trim().into())
    }

    /// sysfs cache sizes are written `32K` / `1M`.
    fn parse_size(text: &str) -> Option<u32> {
        let (digits, scale) = match text.as_bytes().last()? {
            b'K' => (&text[..text.len() - 1], 1024),
            b'M' => (&text[..text.len() - 1], 1024 * 1024),
            b'G' => (&text[..text.len() - 1], 1024 * 1024 * 1024),
            _ => (text, 1),
        };
        digits.parse::<u32>().ok()?.checked_mul(scale)
    }

    /// The inclusive `(lo, hi)` ranges of a `0-3,8` style list. Unparsable parts are skipped.
    fn cpu_ranges(text: &str) -> impl Iterator<Item = (u16, u16)> {
        text.split(',').filter_map(|part| {
            let (lo, hi) = part.split_once('-').unwrap_or((part, part));
            Some((lo.trim().parse::<u16>().ok()?, hi.trim().parse::<u16>().ok()?))
        })
    }

    /// Number of ids in `lo..=hi`: zero for a reversed range, saturating at `u16::MAX`.
    fn range_len(lo: u16, hi: u16) -> u16 {
        match hi.checked_sub(lo) {
            Some(span) => span.saturating_add(1),
            None => 0,
        }
    }

    /// Count CPUs in a `0-3,8` style mask list. `None` if it names none.
    fn count_cpu_list(text: &str) -> Option<u16> {
        let count = cpu_ranges(text).fold(0u16, |n, (lo, hi)| n.saturating_add(range_len(lo, hi)));
        (count > 0).then_some(count)
    }

    /// The CPU this thread is running on, from field 39 of its `stat` line.
    ///
    /// The second field is the thread name in parentheses and may contain spaces,
    /// so counting starts after the last `)`, at field 3.
    fn current_cpu() -> Option<u16> {
        let stat = read("/proc/thread-self/stat")?;
        let (_, fields) = stat.rsplit_once(')')?;
        fields.split_whitespace().nth(36)?.parse().ok()
    }

    pub fn fill(info: &mut CpuInfo) {
        // Cache geometry differs between clusters, so describe the core that is
        // running detection, as `cpuid` does on x86. A caller picks it by pinning.
        let cpu = current_cpu().unwrap_or(0);

        for index in 0..10 {
            let dir = std::format!("/sys/devices/system/cpu/cpu{cpu}/cache/index{index}");
            let Some(level) = read(&std::format!("{dir}/level")).and_then(|s| s.parse::<u8>().ok()) else {
                break; // no more cache levels described
            };

            let Some(size) = read(&std::format!("{dir}/size")).and_then(|s| parse_size(&s)) else {
                continue;
            };

            let kind = match read(&std::format!("{dir}/type")).as_deref() {
                Some("Data") => CacheKind::Data,
                Some("Instruction") => CacheKind::Instruction,
                _ => CacheKind::Unified,
            };

            let entry = CacheInfo {
                size,
                line_size: read(&std::format!("{dir}/coherency_line_size")).and_then(|s| s.parse().ok()),
                associativity: read(&std::format!("{dir}/ways_of_associativity")).and_then(|s| s.parse().ok()),
                shared_by: read(&std::format!("{dir}/shared_cpu_list")).and_then(|s| count_cpu_list(&s)),
                kind,
            };

            match (level, kind) {
                (1, CacheKind::Instruction) => info.l1i = Some(entry),
                (1, _) => info.l1d = Some(entry),
                (2, _) => info.l2 = Some(entry),
                (3, _) => info.l3 = Some(entry),
                _ => {}
            }
        }

        info.topology.threads_per_core = read(&std::format!(
            "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        ))
        .and_then(|s| count_cpu_list(&s));

        let logical = std::thread::available_parallelism()
            .ok()
            .and_then(|n| u16::try_from(n.get()).ok());
        info.topology.logical_cores = logical;

        if let (Some(logical), Some(per_core)) = (logical, info.topology.threads_per_core)
            && per_core > 0
        {
            // Rounded up: an affinity mask can leave fewer CPUs than one core has threads.
            info.topology.physical_cores = Some(logical.div_ceil(per_core));
        }

        // big.LITTLE: the scheduler's per-CPU capacity (1024 = the biggest core
        // on the machine). Differing values are exactly what "hybrid" means here.
        // Every present CPU is read, not just the ones this process may use.
        if let Some(present) = read("/sys/devices/system/cpu/present") {
            let mut capacities = std::vec::Vec::new();
            'scan: for (lo, hi) in cpu_ranges(&present) {
                for cpu in lo..=hi {
                    let path = std::format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity");
                    match read(&path).and_then(|s| s.parse::<u32>().ok()) {
                        Some(capacity) => capacities.push(capacity),
                        // Not every kernel/arch exports capacities; all or nothing.
                        None => {
                            capacities.clear();
                            break 'scan;
                        }
                    }
                }
            }

            if let Some(&max) = capacities.iter().max() {
                let big = capacities.iter().filter(|&&c| c == max).count();
                let little = capacities.len() - big;
                if little > 0 {
                    info.hybrid = true;
                    info.topology.performance_cores = u16::try_from(big).ok();
                    info.topology.efficiency_cores = u16::try_from(little).ok();
                }
            }
        }
    }
}
