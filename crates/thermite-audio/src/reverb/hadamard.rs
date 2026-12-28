//! Hadamard feedback-delay-network reverbs: [`HadamardReverb`],
//! [`DiffuseHadamardReverb`] and [`CascadeHadamardReverb`].
//!
//! All three are a feedback loop around a bank of lines with a normalized Hadamard
//! matrix `H / sqrt(N)` as the feedback, so with `fb` held for one sample,
//! `y = line(x + fb)`, `fb = H y / sqrt(N)`. Lanes are lines (`N = K * LANES`, one
//! reverb instance), each with its own delay length, so the line reads are gathers.
//! The line memory is rows of `N` elements in a caller's slice.
//!
//! [`crate::reverb::fdn::Fdn`] cannot express these: its lines feed back through
//! two first-order shelves per line tuned to band decay times, its input is mono with
//! random signs and its output two Hadamard rows, while these lines end in a 3-tap
//! FIR ([`HadamardReverb`], [`CascadeHadamardReverb`]) or a modulated tap, a Schroeder
//! allpass and a user filter ([`DiffuseHadamardReverb`]), take the stereo input on
//! alternate lines and are panned out along an S curve.

use num_traits::{NumCast, ToPrimitive};
use thermite::const_splat;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::fdn::Hadamard;
use super::hadamard_lines::Lines;
use thermite_dsp::math::{flush, int};
use thermite_dsp::node::Node;
use thermite_dsp::noise::{Spline, ValueNoise};

/// `reverb_stereo`'s 32 line delays in microseconds for a 10 m room (`prelude.rs:1739-1744`,
/// "optimized delay times for a 32-channel FDN from a legacy project").
pub const REVERB_STEREO_DELAYS_US: [i64; 32] = [
    73904, 52918, 66238, 66387, 37783, 80073, 50961, 75900, 43646, 72095, 56194, 45961, 58934, 68016, 47529, 58156,
    72972, 36084, 62715, 76377, 44339, 76725, 77884, 46126, 67741, 49800, 51709, 82923, 70121, 79315, 55039, 81859,
];

/// `reverb4_stereo`'s 32 line delays in nanoseconds (`prelude.rs:1875-1908`, "optimized
/// delay times from `optimize.rs` example. Fitness -4546"): 16 for each of its two
/// networks.
pub const REVERB4_DELAYS_NS: [i64; 32] = [
    59326634, 47782910, 69954490, 39300100, 41604012, 62158250, 52269846, 43227978, 69661070, 31615064, 68442000,
    37332155, 32944717, 34493037, 67875660, 38824916, 68260126, 68044715, 68807600, 66724524, 51293883, 60231730,
    40897705, 31507637, 60309593, 49584292, 45320720, 56379095, 35180368, 41291796, 46129026, 55046050,
];

/// `reverb2_stereo`'s Schroeder allpass delays in samples at 44.1 kHz (`prelude.rs:1792-1796`).
pub const REVERB2_ALLPASS: [usize; 45] = [
    11, 13, 17, 23, 31, 41, 53, 71, 97, 113, 131, 163, 193, 223, 241, 269, 293, 311, 337, 359, 397, 421, 449, 479, 503,
    523, 557, 571, 601, 631, 653, 677, 709, 733, 757, 787, 809, 827, 857, 877, 911, 929, 953, 977, 1009,
];

#[thermite::no_panic_all]
impl Lines {
    /// Element indices of lane `j` of vector `k`'s lines, `delay` rows before row `i`.
    /// The counter `i` wraps freely: rows divide 2^32, so its low 32 bits mask the same.
    #[inline(always)]
    pub(super) fn indices<V: FloatVectorWithBits>(&self, i: usize, k: usize, delay: V::Bits) -> V::Bits
    where
        <V::Bits as GenericVector>::Element: NumCast,
    {
        let (base, mask, n) = self.u32s();
        let row = (V::Bits::splat(int(i as u32)) - delay) & V::Bits::splat(int(mask));
        (row + V::Bits::splat(int(base))).mullo(V::Bits::splat(int(n)))
            + V::Bits::splat(int((k * V::LANES) as u32))
            + V::Bits::indexed()
    }
}

/// Gathers without bounds checks.
///
/// # Safety
///
/// Every lane of `idx` must be below `buf.len()`.
#[inline(always)]
#[thermite::no_panic]
unsafe fn gather<V: FloatVectorWithBits>(buf: &[V::Element], idx: V::Bits) -> V
where
    V::Bits: VectorIndices<V>,
{
    unsafe { <V::Bits as VectorIndices<V>>::gather_ptr(buf.as_ptr(), idx) }
}

/// `round(seconds * sample_rate)`.
#[inline(always)]
fn samples<E: FloatElement + ToPrimitive>(seconds: E, sample_rate: u32) -> usize {
    let s = seconds * E::from_int(sample_rate as thermite::LargeInt);
    (s + const { E::ConstRatio::<1, 2>::VALUE })
        .to_usize()
        .expect("finite, non-negative delay")
}

/// Per-line gains turning a stereo pair into line inputs and lines into a stereo pair.
#[derive(Debug, Clone, Copy)]
struct StereoMix<V, const K: usize> {
    in_l: [V; K],
    in_r: [V; K],
    out_l: [V; K],
    out_r: [V; K],
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath + thermite::math::RealMath, const K: usize> StereoMix<V, K> {
    /// Line `i` takes input `i % 2`, and the output is the sum over lines of
    /// `pan(lerp(-1, 1, smooth9(i / (N - 1))))` times `gain`.
    #[inline(always)]
    fn alternate_in_s_curve_out(gain: V) -> Self {
        let n = K * V::LANES;
        let mut mix = Self {
            in_l: [V::ZERO; K],
            in_r: [V::ZERO; K],
            out_l: [V::ZERO; K],
            out_r: [V::ZERO; K],
        };
        let last = V::Element::from_int((n - 1) as thermite::LargeInt);
        for k in 0..K {
            let mut x = V::ZERO;
            for j in 0..V::LANES {
                let i = k * V::LANES + j;
                let (l, r) = if i % 2 == 0 {
                    (V::Element::ONE, V::Element::ZERO)
                } else {
                    (V::Element::ZERO, V::Element::ONE)
                };
                mix.in_l[k] = mix.in_l[k].insertv(j, l);
                mix.in_r[k] = mix.in_r[k].insertv(j, r);
                x = x.insertv(j, V::Element::from_int(i as thermite::LargeInt) / last);
            }
            let (pl, pr) = crate::spatial::pan::pan_weights(x.smoothstep::<5>(None).mix(-V::ONE, V::ONE));
            (mix.out_l[k], mix.out_r[k]) = (pl * gain, pr * gain);
        }
        mix
    }

    /// Line inputs from `l`, `r`.
    #[inline(always)]
    fn split(&self, l: V::Element, r: V::Element) -> [V; K] {
        let (l, r) = (V::splat(l), V::splat(r));
        let mut x = [V::ZERO; K];
        for k in 0..K {
            x[k] = self.in_l[k].mul_adde(l, self.in_r[k] * r);
        }
        x
    }

    /// The stereo mix of `y`.
    #[inline(always)]
    fn join(&self, y: &[V; K]) -> (V::Element, V::Element) {
        let (mut l, mut r) = (V::ZERO, V::ZERO);
        for k in 0..K {
            l = self.out_l[k].mul_adde(y[k], l);
            r = self.out_r[k].mul_adde(y[k], r);
        }
        (l.sum_elements(), r.sum_elements())
    }
}

/// A Hadamard FDN of lines that are a delay `d_i` then a 3-tap FIR `(w0, w1, w2)`
/// (oldest tap first): with
/// the line input `u = x + fb`, line `i` outputs `w2 u[n - d_i] + w1 u[n - d_i - 1] + w0
/// u[n - d_i - 2]` (the FIR's history is the delay line's own past), and `fb = H y /
/// sqrt(N)`.
#[derive(Debug, Clone, Copy)]
pub struct HadamardFdn<V: FloatVectorWithBits, const K: usize> {
    lines: Lines,
    i: usize,
    delay: [V::Bits; K],
    weights: [[V; 3]; K],
    /// Last sample's rows `d` and `d + 1` back: this sample's `d + 1` and `d + 2`.
    window: [[V; 2]; K],
    /// The window is not yet loaded (new or reset).
    fresh: bool,
    fb: [V; K],
    hadamard: Hadamard<V>,
    scale: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMath + thermite::math::RealMath, const K: usize> HadamardFdn<V, K>
where
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    /// Lines in the network.
    pub const LINES: usize = K * V::LANES;

    /// A network with line `i` delayed `delays[i]` samples and FIR `weights[i]`
    /// (oldest tap first), its rows starting at row `base` of the buffer.
    ///
    /// # Panics
    ///
    /// If the counts are wrong, `LINES` is not a power of two, or the buffer would
    /// reach 2^31 elements.
    #[inline(always)]
    #[may_panic]
    pub fn new(delays: &[usize], weights: &[[V::Element; 3]], base: usize) -> Self {
        let (l, n) = (V::LANES, Self::LINES);
        assert!(
            n.is_power_of_two() && K.is_power_of_two(),
            "the line count must be a power of two"
        );
        assert!(delays.len() == n && weights.len() == n, "one delay and FIR per line");
        let max = delays.iter().copied().max().expect("lines");
        let mut delay = [V::Bits::splat(int(0)); K];
        let mut w = [[V::ZERO; 3]; K];
        for k in 0..K {
            for j in 0..l {
                delay[k] = delay[k].insertv(j, int(delays[k * l + j] as u32));
                for t in 0..3 {
                    w[k][t] = w[k][t].insertv(j, weights[k * l + j][t]);
                }
            }
        }
        // Gather indices are 32 bits (read as signed on x86), and `step` trusts its length
        // check not to wrap: every element index stays below 2^31 (proved in
        // `hadamard_lines`).
        // Rows for the delay and the FIR's two older taps, plus the row being written.
        let Some(lines) = Lines::new(n, max.saturating_add(3), base) else {
            panic!("the network's buffer must stay below 2^31 elements");
        };
        let scale = V::ONE / V::splat(V::Element::from_int(n as thermite::LargeInt)).sqrt();
        Self {
            lines,
            i: 0,
            delay,
            weights: w,
            window: [[V::ZERO; 2]; K],
            fresh: true,
            fb: [V::ZERO; K],
            hadamard: Hadamard::new(),
            scale,
        }
    }

    /// Rows of buffer the network uses after its base row.
    #[inline(always)]
    pub fn rows(&self) -> usize {
        self.lines.rows()
    }

    /// The first buffer row the network uses.
    #[inline(always)]
    pub fn base(&self) -> usize {
        self.lines.base()
    }

    /// Elements of buffer up to the network's last row, `(base + rows) * LINES`, below
    /// 2^31.
    #[inline(always)]
    pub fn end(&self) -> usize {
        self.lines.end()
    }

    /// One sample: line inputs `x` in, line outputs `y` out, with no bounds checks on
    /// `buf` (the owning reverb checks its whole buffer once).
    ///
    /// # Safety
    ///
    /// `buf` holds at least `(base + rows) * LINES` elements (below 2^31, `new`).
    #[inline(always)]
    unsafe fn step_unchecked<P: Policy>(&mut self, buf: &mut [V::Element], x: &[V; K]) -> [V; K] {
        let l = V::LANES;
        // SAFETY: the row counter `i` falls on holds `n` elements ending by `end()`
        // (proved in `hadamard_lines`), inside `buf` (contract).
        let row = unsafe { buf.as_mut_ptr().add(self.lines.row(self.i)) };
        for k in 0..K {
            unsafe { flush::<V, P>(x[k] + self.fb[k]).store_unaligned(row.add(k * l)) };
        }
        let b: &[V::Element] = buf;
        let one = V::Bits::splat(int(1));
        let mut y = [V::ZERO; K];
        // The read slides one row per sample: only the newest row is gathered. No row it
        // keeps is written again before it leaves the window.
        let fresh = self.fresh;
        self.fresh = false;
        for k in 0..K {
            let d = self.delay[k];
            let w = self.weights[k];
            // SAFETY: indices are masked rows of this network, inside `buf` (contract).
            y[k] = unsafe {
                let g0 = gather::<V>(b, self.lines.indices::<V>(self.i, k, d));
                let [g1, g2] = if fresh {
                    [
                        gather::<V>(b, self.lines.indices::<V>(self.i, k, d + one)),
                        gather::<V>(b, self.lines.indices::<V>(self.i, k, d + one + one)),
                    ]
                } else {
                    self.window[k]
                };
                self.window[k] = [g0, g1];
                let s = w[2] * g0;
                let s = w[1].mul_adde(g1, s);
                w[0].mul_adde(g2, s)
            };
        }
        let mut q = y;
        self.hadamard.apply(&mut q);
        for k in 0..K {
            self.fb[k] = flush::<V, P>(q[k] * self.scale);
        }
        self.i = self.i.wrapping_add(1);
        y
    }

    /// Clears the feedback and position. The caller zeroes the buffer.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.i = 0;
        self.fb = [V::ZERO; K];
        self.fresh = true;
    }
}

/// Stereo Hadamard reverb: a 32-line [`HadamardFdn`] (so
/// `K * LANES = 32`), line `i` delayed `DELAYS[i] room_size / 10` seconds (36 to 83 ms
/// at 10 m) through `fir3(1 - damping) * a`, `a = 10^(-3 * 0.03 room_size / 10 /
/// time)`. The left input feeds the even lines, the right the odd, and the lines are panned
/// along an S curve and scaled by 1/16.
#[derive(Debug, Clone, Copy)]
pub struct HadamardReverb<V: FloatVectorWithBits, const K: usize> {
    /// The 32-line network, its rows from row 0. Private: the unchecked tick trusts
    /// that layout.
    fdn: HadamardFdn<V, K>,
    mix: StereoMix<V, K>,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMath + thermite::math::RealMath, const K: usize> HadamardReverb<V, K>
where
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
    V::Element: ToPrimitive,
{
    /// The reverb at `sample_rate` Hz: room size
    /// in meters, decay `time` in seconds (T60), `damping` 0...1.
    ///
    /// # Panics
    ///
    /// If `K * LANES != 32`.
    #[inline(always)]
    #[may_panic]
    pub fn new(sample_rate: u32, room_size: V::Element, time: V::Element, damping: V::Element) -> Self {
        assert_eq!(K * V::LANES, 32, "reverb_stereo has 32 lines");
        let ten = const { <V::Element as FloatElement>::ConstInt::<10>::VALUE };
        let delays: [usize; 32] = core::array::from_fn(|i| {
            samples(
                V::Element::from_ratio(REVERB_STEREO_DELAYS_US[i], 1_000_000) * room_size / ten,
                sample_rate,
            )
        });
        let per: V = const_splat!(ratio <V::Element>: -9 / 100);
        let a = (per * V::splat(room_size / ten / time) * V::LN_10).exp().extract::<0>();
        let alpha = (V::Element::ONE - damping + V::Element::ONE)
            * const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE };
        let beta = (V::Element::ONE - alpha) * const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE };
        let weights = [[beta * a, alpha * a, beta * a]; 32];
        let gain: V = thermite::const_splat!(ratio <V::Element>: 1 / 16);
        Self {
            fdn: HadamardFdn::new(&delays, &weights, 0),
            mix: StereoMix::alternate_in_s_curve_out(gain),
        }
    }

    /// Elements of buffer needed.
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        // The network starts at row 0 (`new`, `set_fdn`).
        self.fdn.end()
    }

    /// The 32-line network.
    #[inline(always)]
    pub fn fdn(&self) -> &HadamardFdn<V, K> {
        &self.fdn
    }

    /// Replaces the network (custom delays or FIRs). Its state carries over as built;
    /// [`buffer_len`](Self::buffer_len) follows the new network's rows.
    ///
    /// # Panics
    ///
    /// If `fdn` does not start at buffer row 0.
    #[inline(always)]
    #[may_panic]
    pub fn set_fdn(&mut self, fdn: HadamardFdn<V, K>) {
        assert_eq!(fdn.base(), 0, "the reverb's network starts at row 0");
        self.fdn = fdn;
    }

    /// One stereo sample under policy `P` (its denormal behavior).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    /// [`tick_unchecked_p`](Self::tick_unchecked_p) is the form with no panic.
    #[inline(always)]
    #[may_panic]
    pub fn tick_p<P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        l: V::Element,
        r: V::Element,
    ) -> (V::Element, V::Element) {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the reverb needs");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, l, r) }
    }

    /// [`tick_p`](Self::tick_p) with no bounds checks on `buf`: nothing in it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn tick_unchecked_p<P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        l: V::Element,
        r: V::Element,
    ) -> (V::Element, V::Element) {
        let x = self.mix.split(l, r);
        // SAFETY: the network starts at row 0 (`new`, `set_fdn`) and has 32 lines, so
        // its `(base + rows) LINES` is `buffer_len()`.
        let y = unsafe { self.fdn.step_unchecked::<P>(buf, &x) };
        self.mix.join(&y)
    }

    /// [`tick_p`](Self::tick_p) under the default policy.
    ///
    /// # Panics
    ///
    /// As [`tick_p`](Self::tick_p).
    #[inline(always)]
    #[may_panic]
    pub fn tick(&mut self, buf: &mut [V::Element], l: V::Element, r: V::Element) -> (V::Element, V::Element) {
        self.tick_p::<crate::policy::DefaultAudioPolicy>(buf, l, r)
    }

    /// Clears the state. The caller zeroes the buffer.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.fdn.reset();
    }
}

/// Cascaded stereo Hadamard reverb: two cascaded 16-line [`HadamardFdn`]s
/// (`K * LANES = 16`), delays `REVERB4_DELAYS[i] max(room_size, 15) / 10` seconds
/// (room sizes under 15 m sound poor, so they are raised to 15), every line ending in
/// the sign-inverting lowpass `(-a/4, -a/2, -a/4)` with `a = 10^(-3 * 0.03 / time)`.
/// Stereo in on alternate lines of the first, the first's even and odd lines averaged
/// into the second's alternate lines, and the second's lines panned along an S curve,
/// times 1/4.
#[derive(Debug, Clone, Copy)]
pub struct CascadeHadamardReverb<V: FloatVectorWithBits, const K: usize> {
    /// The network taking the stereo input, its rows from row 0. Private, as
    /// `second`: the unchecked tick trusts the layout.
    first: HadamardFdn<V, K>,
    /// The network fed by `first`, panned to the output, its rows right after
    /// `first`'s.
    second: HadamardFdn<V, K>,
    join: StereoMix<V, K>,
    mix: StereoMix<V, K>,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMath + thermite::math::RealMath, const K: usize> CascadeHadamardReverb<V, K>
where
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
    V::Element: ToPrimitive,
{
    /// The reverb at `sample_rate` Hz: room size in
    /// meters, decay `time` in seconds (T60).
    ///
    /// # Panics
    ///
    /// If `K * LANES != 16`.
    #[inline(always)]
    #[may_panic]
    pub fn new(sample_rate: u32, room_size: V::Element, time: V::Element) -> Self {
        assert_eq!(K * V::LANES, 16, "reverb4_stereo has two networks of 16 lines");
        let fifteen = const { <V::Element as FloatElement>::ConstInt::<15>::VALUE };
        let scale = (if room_size > fifteen { room_size } else { fifteen })
            / const { <V::Element as FloatElement>::ConstInt::<10>::VALUE };
        let delays: [usize; 32] = core::array::from_fn(|i| {
            samples(
                V::Element::from_ratio(REVERB4_DELAYS_NS[i], 1_000_000_000) * scale,
                sample_rate,
            )
        });
        let per: V = const_splat!(ratio <V::Element>: -9 / 100);
        let a = (per / V::splat(time) * V::LN_10).exp().extract::<0>();
        let quarter = a * const { <V::Element as FloatElement>::ConstRatio::<{ -1 }, 4>::VALUE };
        let weights = [[quarter, quarter + quarter, quarter]; 16];
        let first = HadamardFdn::new(&delays[..16], &weights, 0);
        let second = HadamardFdn::new(&delays[16..], &weights, first.rows());
        // The mean of the even lines and of the odd lines.
        let mut join = StereoMix::alternate_in_s_curve_out(V::ZERO);
        let eighth: V = thermite::const_splat!(ratio <V::Element>: 1 / 8);
        (join.out_l, join.out_r) = (join.in_l.map(|g| g * eighth), join.in_r.map(|g| g * eighth));
        Self {
            first,
            second,
            join,
            mix: StereoMix::alternate_in_s_curve_out(thermite::const_splat!(ratio <V::Element>: 1 / 4)),
        }
    }

    /// Elements of buffer needed (both networks).
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        // `second` starts right after `first` (`new`, `set_networks`).
        self.second.end()
    }

    /// The network taking the stereo input.
    #[inline(always)]
    pub fn first(&self) -> &HadamardFdn<V, K> {
        &self.first
    }

    /// The network fed by [`first`](Self::first), panned to the output.
    #[inline(always)]
    pub fn second(&self) -> &HadamardFdn<V, K> {
        &self.second
    }

    /// Replaces both networks (custom delays or FIRs). Their state carries over as
    /// built; [`buffer_len`](Self::buffer_len) follows their rows.
    ///
    /// # Panics
    ///
    /// If `first` does not start at buffer row 0, or `second` does not start right
    /// after `first`'s rows.
    #[inline(always)]
    #[may_panic]
    pub fn set_networks(&mut self, first: HadamardFdn<V, K>, second: HadamardFdn<V, K>) {
        assert_eq!(first.base(), 0, "the first network starts at row 0");
        assert_eq!(second.base(), first.rows(), "the second network starts after the first");
        (self.first, self.second) = (first, second);
    }

    /// One stereo sample under policy `P` (its denormal behavior).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    /// [`tick_unchecked_p`](Self::tick_unchecked_p) is the form with no panic.
    #[inline(always)]
    #[may_panic]
    pub fn tick_p<P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        l: V::Element,
        r: V::Element,
    ) -> (V::Element, V::Element) {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the reverb needs");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, l, r) }
    }

    /// [`tick_p`](Self::tick_p) with no bounds checks on `buf`: nothing in it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn tick_unchecked_p<P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        l: V::Element,
        r: V::Element,
    ) -> (V::Element, V::Element) {
        let x = self.join.split(l, r);
        // SAFETY (both steps): 16-line networks at rows 0 and `first.rows()` (`new`,
        // `set_networks`), so each one's `(base + rows) LINES` is at most
        // `buffer_len()`.
        let y = unsafe { self.first.step_unchecked::<P>(buf, &x) };
        let (l, r) = self.join.join(&y);
        let x = self.join.split(l, r);
        let y = unsafe { self.second.step_unchecked::<P>(buf, &x) };
        self.mix.join(&y)
    }

    /// [`tick_p`](Self::tick_p) under the default policy.
    ///
    /// # Panics
    ///
    /// As [`tick_p`](Self::tick_p).
    #[inline(always)]
    #[may_panic]
    pub fn tick(&mut self, buf: &mut [V::Element], l: V::Element, r: V::Element) -> (V::Element, V::Element) {
        self.tick_p::<crate::policy::DefaultAudioPolicy>(buf, l, r)
    }

    /// Clears the state. The caller zeroes the buffer.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.first.reset();
        self.second.reset();
    }
}

/// A scalar Schroeder allpass (coefficient `c` nested around a `d` sample delay, total
/// delay `d + 1` samples) in a shared buffer, driven by the owner's counter.
#[derive(Debug, Clone, Copy)]
struct ScalarAllpass {
    base: usize,
    rows: usize,
    len: usize,
}

#[thermite::no_panic_all]
impl ScalarAllpass {
    /// One sample at tick `t`, the stored state flushed as `P` says (on lane 0 of `V`).
    #[inline(always)]
    fn step<V: FloatVector, P: Policy>(
        &self,
        buf: &mut [V::Element],
        t: usize,
        c: V::Element,
        x: V::Element,
    ) -> V::Element {
        let mask = self.rows - 1;
        // In bounds: the only caller asserts `buf.len() >= buffer_len()`.
        let z = buf
            .get(self.base + (t.wrapping_sub(self.len) & mask))
            .copied()
            .unwrap_or(V::Element::ZERO);
        let v = flush::<V, P>(V::splat(x - c * z)).extract::<0>();
        if let Some(s) = buf.get_mut(self.base + (t & mask)) {
            *s = v;
        }
        c * v + z
    }
}

/// Diffuse stereo Hadamard reverb, a 32-line hybrid FDN (`K * LANES = 32`). Line `i`
/// (with `j` its interleaved partner index: `2 i` for `i < 16`, else `2 (31 - i) + 1`):
///
/// ```text
/// filter(u) * a -> tap_linear at d_j +- 1 ms (spline-noise LFO) -> Schroeder allpass
///                  (coefficient lerp(0.5, 0.9, diffusion), delay ALLPASS[j] at 44.1 kHz)
/// ```
///
/// with `room_size` clamped to 10...30 m, `d_min = 0.010 + 0.003 room_size`, `d_max =
/// max(2 d_min, d_min + 0.062)`, `d_j = d_min + j (d_max - d_min) / 32 - allpass_j`, `a =
/// 10^(-3 * 0.5 d_min / time)`. The LFO is `lerp11(d_j - 1 ms, d_j + 1 ms,
/// spline_noise(i, t modulation_speed / 2))` sampled every exactly 10 ms and ramped,
/// like [`crate::envelope::Envelope`]. Pre-diffusers are nested allpasses (0.618) at 224
/// and 340 samples (left) and 247 and 366 (right) at 44.1 kHz. Stereo in on alternate
/// lines, out along an S curve, times 1/8.
///
/// `filter` (a per-lane [`Node`], such as an 8 kHz one-pole lowpass) runs inside
/// the loop on each vector of lines.
#[derive(Debug, Clone)]
pub struct DiffuseHadamardReverb<V: FloatVectorWithBits, F, const K: usize> {
    filters: [F; K],
    a: V,
    coeff: V,
    /// Allpass delay per line in samples (`v` from this many ticks ago).
    allpass: [V::Bits; K],
    z: [V; K],
    lo: [V; K],
    hi: [V; K],
    lfo: [ValueNoise<V, Spline, 1>; K],
    lfo_value: [V; K],
    lfo_slope: [V; K],
    lfo_next: [V; K],
    lfo_rate: V,
    interval: usize,
    countdown: usize,
    sample_rate: V,
    sample_duration: V,
    fb: [V; K],
    hadamard: Hadamard<V>,
    scale: V,
    taps: Lines,
    nest: Lines,
    pre: [ScalarAllpass; 4],
    mix: StereoMix<V, K>,
    t: usize,
}

impl<V: FloatVectorWithBits + TranscendentalMath + thermite::math::RealMath, F: Node<V> + Clone, const K: usize> DiffuseHadamardReverb<V, F, K>
where
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
    V::Element: ToPrimitive,
{
    /// The reverb at `sample_rate` Hz: room size in meters, decay `time` in seconds
    /// (T60), `diffusion` 0...1, `modulation_speed` scaling the LFO rate. `filter` is
    /// cloned per vector of
    /// lines.
    ///
    /// # Panics
    ///
    /// If `K * LANES != 32`, or the sample rate is so high the buffer would reach 2^31
    /// elements.
    // RULE ZERO: runs once at construction (one `exp`, per-lane inserts, closures that
    // only size buffers). Move into a dispatched helper if it grows.
    pub fn new(
        sample_rate: u32,
        room_size: V::Element,
        time: V::Element,
        diffusion: V::Element,
        modulation_speed: V::Element,
        filter: F,
    ) -> Self {
        let (l, n) = (V::LANES, K * V::LANES);
        assert_eq!(n, 32, "reverb2_stereo has 32 lines");
        let e = |x: i64| V::Element::from_int(x);
        let room = room_size.max_e(e(10)).min_e(e(30));
        let d_min = const { <V::Element as FloatElement>::ConstRatio::<10, 1000>::VALUE }
            + room * const { <V::Element as FloatElement>::ConstRatio::<3, 1000>::VALUE };
        let d_max =
            (d_min + d_min).max_e(d_min + const { <V::Element as FloatElement>::ConstRatio::<62, 1000>::VALUE });
        let d_step = (d_max - d_min) / e(32);
        let fs = e(sample_rate as i64);
        let per: V = const_splat!(ratio <V::Element>: -3 / 2);
        let a = (per * V::splat(d_min / time) * V::LN_10).exp();
        let coeff = V::splat(diffusion).mix(
            thermite::const_splat!(ratio <V::Element>: 1 / 2),
            thermite::const_splat!(ratio <V::Element>: 9 / 10),
        );
        let dv = const { <V::Element as FloatElement>::ConstRatio::<1, 1000>::VALUE };

        let (mut lo, mut hi, mut allpass) = ([V::ZERO; K], [V::ZERO; K], [V::Bits::splat(int(0)); K]);
        let (mut max_tap, mut max_nest) = (0usize, 0usize);
        for k in 0..K {
            for j in 0..l {
                let i = k * l + j;
                let jj = if i < 16 { 2 * i } else { 2 * (31 - i) + 1 };
                let ap = V::Element::from_ratio(REVERB2_ALLPASS[jj] as i64, 44_100);
                let d = d_min + e(jj as i64) * d_step - ap;
                lo[k] = lo[k].insertv(j, d - dv);
                hi[k] = hi[k].insertv(j, d + dv);
                max_tap = max_tap.max(((d + dv) * fs).ceil_e().to_usize().expect("finite delay"));
                // An allpass around a `(allpass - 1) / 44100 s` delay, one more sample held.
                let nest = samples(
                    V::Element::from_ratio(REVERB2_ALLPASS[jj] as i64 - 1, 44_100),
                    sample_rate,
                ) + 1;
                allpass[k] = allpass[k].insertv(j, int(nest as u32));
                max_nest = max_nest.max(nest);
            }
        }
        // Saturating sizes (a ring of `len + 1` rows at least): an absurd sample rate gives
        // an absurd buffer, which the check below rejects instead of wrapping.
        let ring = |len: usize| {
            len.checked_add(1)
                .and_then(usize::checked_next_power_of_two)
                .unwrap_or(usize::MAX)
        };
        // The tap and allpass rings, each below 2^31 elements (proved in `hadamard_lines`);
        // the check below bounds the whole buffer.
        let too_big = "the reverb's buffer must stay below 2^31 elements";
        let Some(taps) = Lines::new(n, max_tap.saturating_add(2), 0) else {
            panic!("{too_big}");
        };
        let Some(nest) = Lines::new(n, max_nest.saturating_add(1), taps.rows()) else {
            panic!("{too_big}");
        };
        let mut base = nest.end();
        let mut pre = |d: usize| {
            let len = samples(V::Element::from_ratio(d as i64, 44_100), sample_rate).saturating_add(1);
            let a = ScalarAllpass {
                base,
                rows: ring(len),
                len,
            };
            base = base.saturating_add(a.rows);
            a
        };
        let pre = [pre(224), pre(340), pre(247), pre(366)];
        // Gather indices are 32 bits (read as signed on x86), and `tick_p` trusts its
        // length check: every element index stays below 2^31.
        assert!(base <= i32::MAX as usize, "{too_big}");

        let lfo = core::array::from_fn(|k| {
            let seeds: [u64; 64] = core::array::from_fn(|j| (k * l + j) as u64);
            ValueNoise::single(Spline, &seeds[..l])
        });
        let interval = samples(
            const { <V::Element as FloatElement>::ConstRatio::<1, 100>::VALUE },
            sample_rate,
        )
        .max(1);
        let mut rev = Self {
            filters: core::array::from_fn(|_| filter.clone()),
            a,
            coeff,
            allpass,
            z: [V::ZERO; K],
            lo,
            hi,
            lfo,
            lfo_value: [V::ZERO; K],
            lfo_slope: [V::ZERO; K],
            lfo_next: [V::ZERO; K],
            lfo_rate: V::splat(modulation_speed * const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE }),
            interval,
            countdown: 0,
            sample_rate: V::splat(fs),
            sample_duration: V::ONE / V::splat(fs),
            fb: [V::ZERO; K],
            hadamard: Hadamard::new(),
            scale: V::ONE / V::splat(e(n as i64)).sqrt(),
            taps,
            nest,
            pre,
            mix: StereoMix::alternate_in_s_curve_out(thermite::const_splat!(ratio <V::Element>: 1 / 8)),
            t: 0,
        };
        rev.reset();
        rev
    }
}

impl<V: FloatVectorWithBits + TranscendentalMath + thermite::math::RealMath, F: Node<V>, const K: usize> DiffuseHadamardReverb<V, F, K>
where
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
    V::Element: ToPrimitive,
{
    /// Elements of buffer needed.
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        let last = self.pre[3];
        last.base + last.rows
    }

    /// The LFO delay (seconds) per line at time `t` seconds: `lerp11(lo, hi, noise)`.
    #[inline(always)]
    fn lfo_at(&mut self, k: usize, t: V) -> V {
        let noise = self.lfo[k].tick(t * self.lfo_rate);
        noise.mul_adde(V::HALF, V::HALF).mix(self.lo[k], self.hi[k])
    }

    /// Clears the loop state, resets the loop filters ([`Node::reset`]) and restarts the
    /// LFOs at time 0. The caller zeroes the buffer.
    #[inline(always)]
    pub fn reset(&mut self) {
        for f in &mut self.filters {
            f.reset();
        }
        self.t = 0;
        self.countdown = 0;
        self.fb = [V::ZERO; K];
        self.z = [V::ZERO; K];
        for k in 0..K {
            let v = self.lfo_at(k, V::ZERO);
            (self.lfo_next[k], self.lfo_value[k]) = (v, v);
        }
    }

    /// One stereo sample under policy `P` (its denormal behavior).
    #[inline(always)]
    pub fn tick_p<P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        l: V::Element,
        r: V::Element,
    ) -> (V::Element, V::Element) {
        let lanes = V::LANES;
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the reverb needs");
        let t = self.t;
        let c = const { <V::Element as FloatElement>::ConstRatio::<618, 1000>::VALUE };
        let pl = self.pre[0].step::<V, P>(buf, t, c, l);
        let pl = self.pre[1].step::<V, P>(buf, t, c, pl);
        let pr = self.pre[2].step::<V, P>(buf, t, c, r);
        let pr = self.pre[3].step::<V, P>(buf, t, c, pr);
        let x = self.mix.split(pl, pr);

        if self.countdown == 0 {
            let span = self.sample_duration * V::splat(V::Element::from_int(self.interval as thermite::LargeInt));
            // Refreshes fall on multiples of `interval`. Their count wraps at 2^24 (over 40
            // hours), so it is exact in every float type.
            let count = (t / self.interval) & 0xFF_FFFF;
            let now = span * V::splat(V::Element::from_int(count as thermite::LargeInt));
            let inv = V::ONE / V::splat(V::Element::from_int(self.interval as thermite::LargeInt));
            for k in 0..K {
                self.lfo_value[k] = self.lfo_next[k];
                self.lfo_next[k] = self.lfo_at(k, now + span);
                self.lfo_slope[k] = (self.lfo_next[k] - self.lfo_value[k]) * inv;
            }
            self.countdown = self.interval;
        }
        self.countdown -= 1;

        // Filter and write each line's input to the tap ring.
        let start = self.taps.row(t);
        for k in 0..K {
            let f = self.filters[k].tick_p::<P>(x[k] + self.fb[k]) * self.a;
            flush::<V, P>(f).copy_to_slice(&mut buf[start + k * lanes..][..lanes]);
        }
        let one = V::Bits::splat(int(1));
        let mut y = [V::ZERO; K];
        for k in 0..K {
            let tap = (self.lfo_value[k].max(self.lo[k]).min(self.hi[k])) * self.sample_rate;
            self.lfo_value[k] += self.lfo_slope[k];
            let floor = tap.floor();
            let d = floor.cast::<V::Bits>();
            let b: &[V::Element] = buf;
            // SAFETY: masked rows of the tap and allpass rings, inside the asserted buffer.
            let (s, z) = unsafe {
                let s0 = gather::<V>(b, self.taps.indices::<V>(t, k, d));
                let s1 = gather::<V>(b, self.taps.indices::<V>(t, k, d + one));
                (
                    (tap - floor).mix(s0, s1),
                    gather::<V>(b, self.nest.indices::<V>(t, k, self.allpass[k])),
                )
            };
            let v = flush::<V, P>(self.coeff.nmul_adde(z, s));
            v.copy_to_slice(&mut buf[self.nest.row(t) + k * lanes..][..lanes]);
            y[k] = self.coeff.mul_adde(v, z);
        }
        let mut q = y;
        self.hadamard.apply(&mut q);
        for k in 0..K {
            self.fb[k] = flush::<V, P>(q[k] * self.scale);
        }
        self.t = t.wrapping_add(1);
        self.mix.join(&y)
    }

    /// [`tick_p`](Self::tick_p) under the default policy.
    #[inline(always)]
    pub fn tick(&mut self, buf: &mut [V::Element], l: V::Element, r: V::Element) -> (V::Element, V::Element) {
        self.tick_p::<crate::policy::DefaultAudioPolicy>(buf, l, r)
    }
}

/// Element-level min / max / ceil for the constructors.
trait ElementOps: Sized {
    fn max_e(self, o: Self) -> Self;
    fn min_e(self, o: Self) -> Self;
    fn ceil_e(self) -> Self;
}

#[thermite::no_panic_all]
impl<E: FloatElement> ElementOps for E {
    #[inline(always)]
    fn max_e(self, o: Self) -> Self {
        if self > o { self } else { o }
    }
    #[inline(always)]
    fn min_e(self, o: Self) -> Self {
        if self < o { self } else { o }
    }
    #[inline(always)]
    fn ceil_e(self) -> Self {
        let f = E::floor(self);
        if f < self { f + E::ONE } else { f }
    }
}

/// Allocated-buffer wrappers.
#[cfg(feature = "alloc")]
mod owned {
    use super::*;

    macro_rules! owned {
        ($(#[$doc:meta])* $name:ident, $inner:ident $(, $f:ident)?) => {
            $(#[$doc])*
            pub struct $name<V: FloatVectorWithBits, $($f,)? const K: usize> {
                /// The reverb. Its line memory is the allocated buffer.
                pub reverb: $inner<V, $($f,)? K>,
                buf: alloc::vec::Vec<V::Element>,
            }
        };
    }

    owned!(
        /// [`HadamardReverb`] with its buffer allocated.
        OwnedHadamardReverb, HadamardReverb
    );
    owned!(
        /// [`CascadeHadamardReverb`] with its buffer allocated.
        OwnedCascadeHadamardReverb, CascadeHadamardReverb
    );
    owned!(
        /// [`DiffuseHadamardReverb`] with its buffer allocated.
        OwnedDiffuseHadamardReverb, DiffuseHadamardReverb, F
    );

    macro_rules! owned_impl {
        ($name:ident, $inner:ident $(, $f:ident)?) => {
            impl<V: FloatVectorWithBits + TranscendentalMath + thermite::math::RealMath, $($f: Node<V>,)? const K: usize> $name<V, $($f,)? K>
            where
                <V::Bits as GenericVector>::Element: NumCast,
                <V::Unsigned as GenericVector>::Element: NumCast,
                V::Bits: VectorIndices<V>,
                V::Element: ToPrimitive,
            {
                /// Allocates a zeroed buffer for `reverb`.
                #[inline(always)]
                pub fn new(reverb: $inner<V, $($f,)? K>) -> Self {
                    let buf = alloc::vec![V::Element::ZERO; reverb.buffer_len()];
                    Self { reverb, buf }
                }

                #[doc = concat!("One stereo sample: [`", stringify!($inner), "::tick`] in the owned buffer.")]
                #[inline(always)]
                pub fn tick(&mut self, l: V::Element, r: V::Element) -> (V::Element, V::Element) {
                    self.reverb.tick(&mut self.buf, l, r)
                }

                /// Clears the reverb and zeroes its buffer.
                #[inline(always)]
                pub fn reset(&mut self) {
                    self.reverb.reset();
                    self.buf.fill(V::Element::ZERO);
                }
            }
        };
    }

    owned_impl!(OwnedHadamardReverb, HadamardReverb);
    owned_impl!(OwnedCascadeHadamardReverb, CascadeHadamardReverb);
    owned_impl!(OwnedDiffuseHadamardReverb, DiffuseHadamardReverb, F);
}

#[cfg(feature = "alloc")]
pub use owned::*;
