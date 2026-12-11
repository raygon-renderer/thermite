//! Plan-time thresholds that are cache sizes in disguise, in one place.
//!
//! Each threshold has a fixed default, measured on a Ryzen 9 5950X (32 MB of L3 shared by the
//! 8 cores of a CCD, so a 4 MB per-core share). Without the `cpu-tuning` feature, or when
//! `thermite-cpu` cannot report the L3 and its sharing, every function here returns that
//! default. With it, each threshold is a fixed multiple of the detected per-core L3 share,
//! chosen so the calibration machine reproduces the default exactly. That is an informed
//! default for other machines, not a measured one.
//!
//! The detection is `thermite_cpu::CpuInfo::get()`, a per-process snapshot, so every plan in
//! a process sees the same values and plan-cache keys need no threshold in them.
//!
//! The per-core share divides the L3 by the cores sharing it (`shared_by` logical processors
//! over `threads_per_core`). On a hybrid part that reports its performance-core count, the
//! divisor is capped at that count: tune for the P cores, the larger cache consumers.

/// Per-core L3 share of the calibration machine: 32 MB over 8 cores.
pub const REFERENCE_L3_SHARE: usize = 4 << 20;

/// Signal bytes from which a single transform takes the streaming two-pass form
/// (`twopass::TwoPass` large form, `single::two_pass_large`).
pub const STREAM_BYTES: usize = 8 << 20;

/// Signal bytes from which two-pass plans and the six-step transpose store non-temporally.
pub const NT_BYTES: usize = 16 << 20;

/// Bytes of one batched group from which `Plan::execute_batched` runs `twopass::LaneMajorTwoPass`.
pub const LANE_MAJOR_BYTES: usize = 16 << 20;

/// Bytes of one batched group below which `twopass::LaneMajorTwoPass` runs in place (no `N`-block
/// intermediate, so the group plus its cross twiddles is the whole footprint).
pub const LANE_MAJOR_IN_PLACE_BYTES: usize = 32 << 20;

/// Signal bytes below which a destroying single two-pass keeps its intermediate in the input:
/// input plus output fit the L3 there, where the preserving form's third buffer would not.
/// Beyond it both spill and the preserving form's streaming intermediate is faster.
pub const SINGLE_DESTROY_BYTES: usize = 32 << 20;

/// Interior block count (`m = N / LANES`) from which a planar single interior uses the
/// six-step. A 256-bit block is 64 bytes, so this is a 32 MB buffer.
pub const MIN_BLOCKS: usize = 1 << 19;

/// Complex-value bytes per block of rows in the real `_many` transforms: each block runs its
/// inner transform, row moves and split/merge while L2-resident. An L2 size, so fixed (not
/// scaled by the L3 share).
pub const REAL_MANY_BLOCK_BYTES: usize = 128 << 10;

/// `STREAM_BYTES` / share: two-pass from 2 shares of signal (the flat chain's ping-pong
/// working set is then 4 shares, half the CCD's L3).
const STREAM_RATIO: usize = 2;
/// `NT_BYTES` / share: non-temporal stores once the ping-pong working set (2x signal)
/// reaches the whole L3, so the stored lines would be evicted before reuse anyway.
const NT_RATIO: usize = 4;
/// `LANE_MAJOR_BYTES` / share: the batched flat chain stays L3-resident longer than the
/// single path (no AoS prologue pass), so it crosses over at the NT scale.
const LANE_MAJOR_RATIO: usize = 4;
/// `LANE_MAJOR_IN_PLACE_BYTES` / share: in place while the group fits the whole L3 but group
/// plus intermediate would not. Beyond it both spill, and the in-place form's slot moves cost
/// more than the intermediate's streaming.
const LANE_MAJOR_IN_PLACE_RATIO: usize = 8;
/// `SINGLE_DESTROY_BYTES` / share: the whole L3 holds the signal and its output.
const SINGLE_DESTROY_RATIO: usize = 8;
/// Six-step bytes / share: the whole CCD's L3.
const SIX_STEP_RATIO: usize = 8;
/// The block size `MIN_BLOCKS` counts in (one 256-bit block of `Complex<f32>`).
const SIX_STEP_BLOCK_BYTES: usize = 64;

/// The per-core L3 share in bytes, from a cache size, its sharing count in logical
/// processors, the threads per core, and the performance-core count of a hybrid part.
/// `None` when the sharing is unknown or the result is zero.
#[must_use]
pub const fn l3_share_from(
    size: u32,
    shared_by: Option<u16>,
    threads_per_core: Option<u16>,
    performance_cores: Option<u16>,
) -> Option<usize> {
    let Some(shared_by) = shared_by else {
        return None;
    };
    let threads = match threads_per_core {
        Some(t) if t > 0 => t,
        _ => 1,
    };
    let mut cores = shared_by / threads;
    if let Some(p) = performance_cores
        && p > 0
        && p < cores
    {
        cores = p;
    }
    if cores == 0 {
        cores = 1;
    }
    let share = size as usize / cores as usize;
    if share == 0 { None } else { Some(share) }
}

/// [`STREAM_BYTES`] at a per-core L3 share of `share` bytes.
#[must_use]
pub const fn stream_bytes_for(share: usize) -> usize {
    share.saturating_mul(STREAM_RATIO)
}

/// [`NT_BYTES`] at a per-core L3 share of `share` bytes.
#[must_use]
pub const fn nt_bytes_for(share: usize) -> usize {
    share.saturating_mul(NT_RATIO)
}

/// [`LANE_MAJOR_BYTES`] at a per-core L3 share of `share` bytes.
#[must_use]
pub const fn lane_major_bytes_for(share: usize) -> usize {
    share.saturating_mul(LANE_MAJOR_RATIO)
}

/// [`LANE_MAJOR_IN_PLACE_BYTES`] at a per-core L3 share of `share` bytes.
#[must_use]
pub const fn lane_major_in_place_bytes_for(share: usize) -> usize {
    share.saturating_mul(LANE_MAJOR_IN_PLACE_RATIO)
}

/// [`SINGLE_DESTROY_BYTES`] at a per-core L3 share of `share` bytes.
#[must_use]
pub const fn single_destroy_bytes_for(share: usize) -> usize {
    share.saturating_mul(SINGLE_DESTROY_RATIO)
}

/// [`MIN_BLOCKS`] at a per-core L3 share of `share` bytes (at least 1).
#[must_use]
pub const fn min_blocks_for(share: usize) -> usize {
    let b = share.saturating_mul(SIX_STEP_RATIO) / SIX_STEP_BLOCK_BYTES;
    if b == 0 { 1 } else { b }
}

/// The detected per-core L3 share, or `None` (feature off, or nothing reported).
#[cfg(feature = "cpu-tuning")]
#[must_use]
pub fn l3_share() -> Option<usize> {
    let info = thermite_cpu::CpuInfo::get();
    let l3 = info.l3()?;
    let topo = info.topology();
    let p = if info.is_hybrid() { topo.performance_cores } else { None };
    l3_share_from(l3.size, l3.shared_by, topo.threads_per_core, p)
}

/// The detected per-core L3 share, or `None` (feature off, or nothing reported).
#[cfg(not(feature = "cpu-tuning"))]
#[inline(always)]
#[must_use]
pub const fn l3_share() -> Option<usize> {
    None
}

/// Signal bytes from which a single transform streams (see [`STREAM_BYTES`]).
#[inline]
#[must_use]
pub fn stream_bytes() -> usize {
    match l3_share() {
        Some(s) => stream_bytes_for(s),
        None => STREAM_BYTES,
    }
}

/// Bytes from which stores go non-temporal (see [`NT_BYTES`]).
#[inline]
#[must_use]
pub fn nt_bytes() -> usize {
    match l3_share() {
        Some(s) => nt_bytes_for(s),
        None => NT_BYTES,
    }
}

/// Group bytes from which batched plans run lane-major two-pass (see [`LANE_MAJOR_BYTES`]).
#[inline]
#[must_use]
pub fn lane_major_bytes() -> usize {
    match l3_share() {
        Some(s) => lane_major_bytes_for(s),
        None => LANE_MAJOR_BYTES,
    }
}

/// Group bytes below which the batched two-pass runs in place (see
/// [`LANE_MAJOR_IN_PLACE_BYTES`]).
#[inline]
#[must_use]
pub fn lane_major_in_place_bytes() -> usize {
    match l3_share() {
        Some(s) => lane_major_in_place_bytes_for(s),
        None => LANE_MAJOR_IN_PLACE_BYTES,
    }
}

/// Signal bytes below which a destroying single two-pass keeps its intermediate in the input
/// (see [`SINGLE_DESTROY_BYTES`]).
#[inline]
#[must_use]
pub fn single_destroy_bytes() -> usize {
    match l3_share() {
        Some(s) => single_destroy_bytes_for(s),
        None => SINGLE_DESTROY_BYTES,
    }
}

/// Interior blocks from which the six-step applies (see [`MIN_BLOCKS`]).
#[inline]
#[must_use]
pub fn min_blocks() -> usize {
    match l3_share() {
        Some(s) => min_blocks_for(s),
        None => MIN_BLOCKS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ratios reproduce the defaults at the calibration machine's geometry, as cpuid
    /// reports it: 32 MB L3, shared by 16 logical processors, 2 threads per core.
    #[test]
    fn calibration_geometry_reproduces_the_defaults() {
        let share = l3_share_from(32 << 20, Some(16), Some(2), None).unwrap();
        assert_eq!(share, REFERENCE_L3_SHARE);
        assert_eq!(stream_bytes_for(share), STREAM_BYTES);
        assert_eq!(nt_bytes_for(share), NT_BYTES);
        assert_eq!(lane_major_bytes_for(share), LANE_MAJOR_BYTES);
        assert_eq!(lane_major_in_place_bytes_for(share), LANE_MAJOR_IN_PLACE_BYTES);
        assert_eq!(single_destroy_bytes_for(share), SINGLE_DESTROY_BYTES);
        assert_eq!(min_blocks_for(share), MIN_BLOCKS);
    }

    /// Without the feature every threshold is exactly the default.
    #[cfg(not(feature = "cpu-tuning"))]
    #[test]
    fn feature_off_is_the_defaults() {
        assert_eq!(l3_share(), None);
        assert_eq!(stream_bytes(), STREAM_BYTES);
        assert_eq!(nt_bytes(), NT_BYTES);
        assert_eq!(lane_major_bytes(), LANE_MAJOR_BYTES);
        assert_eq!(lane_major_in_place_bytes(), LANE_MAJOR_IN_PLACE_BYTES);
        assert_eq!(single_destroy_bytes(), SINGLE_DESTROY_BYTES);
        assert_eq!(min_blocks(), MIN_BLOCKS);
    }

    /// With the feature, on a host reporting the calibration geometry (this one), the live
    /// thresholds are the defaults. Elsewhere they follow the detected share.
    #[cfg(feature = "cpu-tuning")]
    #[test]
    fn feature_on_follows_the_detected_share() {
        let info = thermite_cpu::CpuInfo::get();
        std::println!("l3 {:?}, topology {:?}, share {:?}", info.l3(), info.topology(), l3_share());

        match l3_share() {
            None => {
                assert_eq!(stream_bytes(), STREAM_BYTES);
                assert_eq!(nt_bytes(), NT_BYTES);
                assert_eq!(lane_major_bytes(), LANE_MAJOR_BYTES);
                assert_eq!(min_blocks(), MIN_BLOCKS);
            }
            Some(s) => {
                assert_eq!(stream_bytes(), stream_bytes_for(s));
                assert_eq!(nt_bytes(), nt_bytes_for(s));
                assert_eq!(lane_major_bytes(), lane_major_bytes_for(s));
                assert_eq!(lane_major_in_place_bytes(), lane_major_in_place_bytes_for(s));
                assert_eq!(min_blocks(), min_blocks_for(s));
                if s == REFERENCE_L3_SHARE {
                    assert_eq!(
                        (stream_bytes(), nt_bytes(), lane_major_bytes(), min_blocks()),
                        (STREAM_BYTES, NT_BYTES, LANE_MAJOR_BYTES, MIN_BLOCKS)
                    );
                }
            }
        }
    }

    #[test]
    fn share_handles_synthetic_geometries() {
        // Unknown sharing: no share, so the defaults apply.
        assert_eq!(l3_share_from(32 << 20, None, Some(2), None), None);
        // Missing or zero threads per core counts each logical processor as a core.
        assert_eq!(l3_share_from(32 << 20, Some(16), None, None), Some(2 << 20));
        assert_eq!(l3_share_from(32 << 20, Some(16), Some(0), None), Some(2 << 20));
        // A private cache, or more threads than sharers, is the whole cache.
        assert_eq!(l3_share_from(8 << 20, Some(1), Some(2), None), Some(8 << 20));
        // Hybrid: cap the divisor at the P-core count (36 MB over 32 logical, 8 P cores).
        assert_eq!(l3_share_from(36 << 20, Some(32), Some(2), Some(8)), Some((36 << 20) / 8));
        // A P count above the sharing count changes nothing.
        assert_eq!(l3_share_from(32 << 20, Some(16), Some(2), Some(12)), Some(4 << 20));
        // A zero-byte cache is no information.
        assert_eq!(l3_share_from(0, Some(16), Some(2), None), None);
    }

    #[test]
    fn thresholds_scale_with_the_share_and_stay_ordered() {
        for share in [256usize << 10, 1 << 20, 2 << 20, 4 << 20, 12 << 20, 96 << 20] {
            let (st, nt, lm, mb) = (
                stream_bytes_for(share),
                nt_bytes_for(share),
                lane_major_bytes_for(share),
                min_blocks_for(share),
            );
            assert!(st < nt, "share {share}: stream {st} !< nt {nt}");
            assert!(lm > st && mb * SIX_STEP_BLOCK_BYTES >= nt, "share {share}");
            assert!(lane_major_in_place_bytes_for(share) > lm, "share {share}");
            assert_eq!(stream_bytes_for(2 * share), 2 * st);
            assert_eq!(min_blocks_for(2 * share), 2 * mb);
        }
        assert_eq!(min_blocks_for(1), 1);
        assert_eq!(stream_bytes_for(usize::MAX), usize::MAX);
    }
}
