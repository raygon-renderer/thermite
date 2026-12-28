//! Jon Dattorro's plate reverberator ("Effect Design Part 1: Reverberator and Other
//! Filters", JAES 45(9), 1997, Fig. 1 and Tables 1-2, lengths scaled from its 29761 Hz).
//!
//! Mono in, stereo out. Lanes are independent plates sharing every length and one
//! modulation LFO, so all delay reads are contiguous rows of a caller's slice.

use num_traits::{NumCast, ToPrimitive};
use thermite::const_splat;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::math::flush;
use super::plate_lines::{Line, LineAlloc};
use crate::policy::DefaultAudioPolicy;

/// Dattorro's design sample rate.
pub const PLATE_RATE: u32 = 29_761;

/// `len` samples at 29761 Hz scaled to `sample_rate`, rounded (saturating).
pub const fn scale_29761(len: usize, sample_rate: u32) -> usize {
    len.saturating_mul(sample_rate as usize).saturating_add(PLATE_RATE as usize / 2) / PLATE_RATE as usize
}

#[thermite::no_panic_all]
impl Line {
    // Every method below that takes `buf` has the same contract.
    //
    // SAFETY contract: `buf` holds this line's rows, `(base + len) * LANES` elements.
    // Every row passed to `row` is below `len` (the write position, or reduced modulo
    // `len`), so each access is a whole row of `buf` (`row_offset`, proved in
    // `plate_lines`).

    /// Pointer to ring row `row` (`row < len`).
    #[inline(always)]
    unsafe fn row<V: GenericVector>(&self, buf: &mut [V::Element], row: usize) -> *mut V::Element {
        debug_assert!(row < self.len());
        // SAFETY: per the contract above.
        unsafe { buf.as_mut_ptr().add(self.row_offset(V::LANES, row)) }
    }

    /// The sample written `len` ticks ago (what [`push`](Self::push) returns next).
    #[inline(always)]
    unsafe fn peek<V: GenericVector>(&self, buf: &mut [V::Element]) -> V {
        // SAFETY: the write position is below `len`.
        unsafe { V::load_unaligned(self.row::<V>(buf, self.position())) }
    }

    /// Writes `x` and returns the sample written `len` ticks ago.
    #[inline(always)]
    unsafe fn push<V: GenericVector>(&mut self, buf: &mut [V::Element], x: V) -> V {
        // SAFETY: the write position is below `len`.
        let out = unsafe {
            let r = self.row::<V>(buf, self.position());
            let out = V::load_unaligned(r);
            x.store_unaligned(r);
            out
        };
        self.step();
        out
    }

    /// After a push, the sample pushed `k` ticks before the latest (`k < len`).
    #[inline(always)]
    unsafe fn tap<V: GenericVector>(&self, buf: &mut [V::Element], k: usize) -> V {
        // `len` is at least 1. The `max` shows it, so the remainder has no zero check.
        let len = self.len().max(1);
        // Wrapping, so a `k` past the documented range reads another row of this
        // line instead of overflowing.
        let row = (self.position() + 2 * len - 1).wrapping_sub(k) % len;
        // SAFETY: `row < len`.
        unsafe { V::load_unaligned(self.row::<V>(buf, row)) }
    }

    /// Allpass lattice around this line: `z` = the line's output, `w = x - g z` is
    /// written, `y = z + g w`.
    #[inline(always)]
    unsafe fn allpass<V: FloatVector, P: Policy>(&mut self, buf: &mut [V::Element], x: V, g: V) -> V {
        // SAFETY: the caller's contract is this function's.
        unsafe {
            let z = self.peek::<V>(buf);
            let w = flush::<V, P>(g.nmul_adde(z, x));
            self.push(buf, w);
            g.mul_adde(w, z)
        }
    }
}

/// Dattorro's parameters (Table 1). Lengths and the excursion are in samples at
/// [`PLATE_RATE`] and the one-pole coefficients are per sample at that rate. [`Plate::new`]
/// converts them to the running rate.
#[derive(Debug, Clone, Copy)]
pub struct PlateParams<V> {
    /// Predelay in samples at the running rate.
    pub predelay: usize,
    /// Input lowpass, `bw = bandwidth x + (1 - bandwidth) bw` (0.9995).
    pub bandwidth: V,
    /// Input diffusers 1-2 (0.75).
    pub input_diffusion_1: V,
    /// Input diffusers 3-4 (0.625).
    pub input_diffusion_2: V,
    /// Tank gain per pass (0.5).
    pub decay: V,
    /// Modulated tank allpasses, applied negated (0.7).
    pub decay_diffusion_1: V,
    /// Fixed tank allpasses (0.5, where the paper suggests `clamp(decay + 0.15, 0.25, 0.5)`).
    pub decay_diffusion_2: V,
    /// Tank lowpass, `d = (1 - damping) x + damping d` (0.0005).
    pub damping: V,
    /// Peak modulation excursion in samples at 29761 Hz (16).
    pub excursion: usize,
    /// Modulation rate in Hz (about 1).
    pub mod_rate: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Default for PlateParams<V> {
    #[inline(always)]
    fn default() -> Self {
        Self {
            predelay: 0,
            bandwidth: const_splat!(ratio <V::Element>: 9995 / 10000),
            input_diffusion_1: const_splat!(ratio <V::Element>: 75 / 100),
            input_diffusion_2: const_splat!(ratio <V::Element>: 625 / 1000),
            decay: V::HALF,
            decay_diffusion_1: const_splat!(ratio <V::Element>: 7 / 10),
            decay_diffusion_2: V::HALF,
            damping: const_splat!(ratio <V::Element>: 5 / 10000),
            excursion: 16,
            mod_rate: V::ONE,
        }
    }
}

/// Lengths at 29761 Hz: input allpasses, then each tank half's modulated allpass,
/// delay, allpass, delay.
const INPUT_APS: [usize; 4] = [142, 107, 379, 277];
const LEFT: [usize; 4] = [672, 4453, 1800, 3720];
const RIGHT: [usize; 4] = [908, 4217, 2656, 3163];
/// Output taps at 29761 Hz (Table 2) on, in order, the right delay 1, right allpass,
/// right delay 2, left delay 1, left allpass, left delay 2 (left output), and the
/// mirror for the right output.
const TAPS_L: [usize; 7] = [266, 2974, 1913, 1996, 1990, 187, 1066];
const TAPS_R: [usize; 7] = [353, 3627, 1228, 2673, 2111, 335, 121];

/// One tank half's modulated allpass: a ring longer than its nominal length by the
/// excursion, read at a fractional delay.
#[derive(Debug, Clone, Copy)]
struct ModAllpass {
    line: Line,
    nominal: usize,
}

#[thermite::no_panic_all]
impl ModAllpass {
    /// `z` = the ring at `delay` samples (linear interpolation, `delay >= 1`), `w = x -
    /// g z` written, `y = z + g w`.
    ///
    /// # Safety
    ///
    /// `buf` holds this allpass's line, as [`Line`]'s methods require.
    #[inline(always)]
    unsafe fn tick<V: FloatVectorWithBits, P: Policy>(&mut self, buf: &mut [V::Element], x: V, g: V, delay: V) -> V
    where
        <V::Bits as GenericVector>::Element: NumCast + ToPrimitive,
    {
        let floor = delay.floor();
        let frac = delay - floor;
        // `len` is at least 2 here. The `max` shows it, so the remainders have no zero check.
        let len = self.line.len().max(2);
        let k = floor
            .cast::<V::Bits>()
            .extract::<0>()
            .to_usize()
            .unwrap_or(1)
            .min(len - 2)
            .max(1);
        // The sample written k ticks ago sits k rows before the write position. `k + 1
        // <= len` on any ring of 3 or more rows; a 2-row ring wraps, to a row of the line.
        let i = self.line.position();
        let at = |k: usize| (i + len).wrapping_sub(k) % len;
        // SAFETY: `at` reduces modulo `len`, so both rows are in the line.
        let (a, b) = unsafe {
            (
                V::load_unaligned(self.line.row::<V>(buf, at(k))),
                V::load_unaligned(self.line.row::<V>(buf, at(k + 1))),
            )
        };
        let z = frac.mul_adde(b - a, a);
        let w = flush::<V, P>(g.nmul_adde(z, x));
        // SAFETY: the caller's contract is `push`'s.
        unsafe { self.line.push(buf, w) };
        g.mul_adde(w, z)
    }
}

/// Dattorro's plate. See [`PlateParams`] for the parameters.
#[derive(Debug, Clone, Copy)]
pub struct Plate<V> {
    params: PlateParams<V>,
    bandwidth: V,
    damping: V,
    predelay: Line,
    input: [Line; 4],
    l_mod: ModAllpass,
    l_lines: [Line; 3],
    r_mod: ModAllpass,
    r_lines: [Line; 3],
    taps_l: [usize; 7],
    taps_r: [usize; 7],
    excursion: V,
    bw: V,
    dl: V,
    dr: V,
    /// Quadrature LFO: `(cos, sin)` and its per-sample rotation.
    lfo: (V, V),
    rot: (V, V),
    rows: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMath> Plate<V> {
    /// A plate at `sample_rate` Hz, with `params`' lengths and coefficients converted
    /// from [`PLATE_RATE`].
    #[inline(always)]
    pub fn new(sample_rate: u32, params: PlateParams<V>) -> Self {
        // Saturating sizes: absurd parameters give a buffer no slice can satisfy, never a
        // wrapped one the unchecked line accesses would trust.
        let mut lines = LineAlloc::new();
        let mut line = |len: usize| lines.line(len);
        let s = |len| scale_29761(len, sample_rate);
        let excursion = s(params.excursion);
        let predelay = line(params.predelay);
        let input = INPUT_APS.map(|len| line(s(len)));
        let l_mod = ModAllpass {
            nominal: s(LEFT[0]),
            line: line(s(LEFT[0]).saturating_add(excursion).saturating_add(2)),
        };
        let l_lines = [line(s(LEFT[1])), line(s(LEFT[2])), line(s(LEFT[3]))];
        let r_mod = ModAllpass {
            nominal: s(RIGHT[0]),
            line: line(s(RIGHT[0]).saturating_add(excursion).saturating_add(2)),
        };
        let r_lines = [line(s(RIGHT[1])), line(s(RIGHT[2])), line(s(RIGHT[3]))];

        // One-pole coefficients keep their cutoff: pole' = pole^(29761 / fs).
        let fs = V::splat(<V::Element as FloatElement>::from_int(
            sample_rate as thermite::LargeInt,
        ));
        let ratio = V::splat(<V::Element as FloatElement>::from_int(PLATE_RATE as thermite::LargeInt)) / fs;
        let bandwidth = V::ONE - ((V::ONE - params.bandwidth).ln() * ratio).exp();
        let damping = (params.damping.ln() * ratio).exp();
        let (sin, cos) = (V::TAU * params.mod_rate / fs).sin_cos();

        Self {
            params,
            bandwidth,
            damping,
            predelay,
            input,
            l_mod,
            l_lines,
            r_mod,
            r_lines,
            taps_l: TAPS_L.map(s),
            taps_r: TAPS_R.map(s),
            excursion: V::splat(<V::Element as FloatElement>::from_int(excursion as thermite::LargeInt)),
            bw: V::ZERO,
            dl: V::ZERO,
            dr: V::ZERO,
            lfo: (V::ONE, V::ZERO),
            rot: (cos, sin),
            rows: lines.rows(),
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Plate<V>
where
    <V::Bits as GenericVector>::Element: NumCast + ToPrimitive,
{
    /// Elements of buffer needed.
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        self.rows.saturating_mul(V::LANES)
    }

    /// One sample: mono `x` in (Dattorro feeds `(l + r) / 2`), `(left, right)` out, with
    /// the plate's memory in `buf` ([`buffer_len`](Self::buffer_len) elements, the same
    /// buffer every call).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    /// [`tick_unchecked_p`](Self::tick_unchecked_p) is the form with no panic.
    #[inline(always)]
    #[may_panic]
    pub fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> (V, V) {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the plate's lines");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    /// [`tick_p`](Self::tick_p) with no bounds checks on `buf`: nothing in it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> (V, V) {
        // SAFETY, for the whole body: the lines were laid end to end by `new` and
        // `rows` is their total, so `buf` holds every line's rows.
        unsafe { self.tick_lines::<P>(buf, x) }
    }

    /// The tick's body. Every `Line` and `ModAllpass` call in it has `Line`'s contract.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn tick_lines<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> (V, V) {
        let p = &self.params;
        let x = if p.predelay > 0 { self.predelay.push(buf, x) } else { x };
        self.bw = flush::<V, P>(self.bandwidth.mul_adde(x - self.bw, self.bw));
        let mut d = self.bw;
        for (k, ap) in self.input.iter_mut().enumerate() {
            let g = if k < 2 {
                p.input_diffusion_1
            } else {
                p.input_diffusion_2
            };
            d = ap.allpass::<V, P>(buf, d, g);
        }

        // Quadrature LFO, renormalized each step: k = (3 - |z|^2) / 2.
        let (c, s) = self.lfo;
        let (c, s) = (
            c.mul_adde(self.rot.0, -(s * self.rot.1)),
            s.mul_adde(self.rot.0, c * self.rot.1),
        );
        let three: V = const_splat!(int <V::Element>: 3);
        let k = (three - c.mul_adde(c, s * s)) * V::HALF;
        self.lfo = (c * k, s * k);

        let r_end = self.r_lines[2].peek::<V>(buf);
        let neg_dd1 = -p.decay_diffusion_1;

        // Left half.
        let nominal_l = V::splat(<V::Element as FloatElement>::from_int(
            self.l_mod.nominal as thermite::LargeInt,
        ));
        let l1 = self.l_mod.tick::<V, P>(
            buf,
            p.decay.mul_adde(r_end, d),
            neg_dd1,
            self.excursion.mul_adde(self.lfo.1, nominal_l),
        );
        let l2 = self.l_lines[0].push(buf, l1);
        self.dl = flush::<V, P>(self.damping.mul_adde(self.dl - l2, l2));
        let l4 = self.l_lines[1].allpass::<V, P>(buf, p.decay * self.dl, p.decay_diffusion_2);
        let l_end = self.l_lines[2].push(buf, l4);

        // Right half, LFO in quadrature.
        let nominal_r = V::splat(<V::Element as FloatElement>::from_int(
            self.r_mod.nominal as thermite::LargeInt,
        ));
        let r1 = self.r_mod.tick::<V, P>(
            buf,
            p.decay.mul_adde(l_end, d),
            neg_dd1,
            self.excursion.mul_adde(self.lfo.0, nominal_r),
        );
        let r2 = self.r_lines[0].push(buf, r1);
        self.dr = flush::<V, P>(self.damping.mul_adde(self.dr - r2, r2));
        let r4 = self.r_lines[1].allpass::<V, P>(buf, p.decay * self.dr, p.decay_diffusion_2);
        self.r_lines[2].push(buf, r4);

        let (t, rl, ll) = (&self.taps_l, &self.r_lines, &self.l_lines);
        let yl = ((rl[0].tap::<V>(buf, t[0]) + rl[0].tap::<V>(buf, t[1])) - rl[1].tap::<V>(buf, t[2])
            + rl[2].tap::<V>(buf, t[3]))
            - (ll[0].tap::<V>(buf, t[4]) + ll[1].tap::<V>(buf, t[5]) + ll[2].tap::<V>(buf, t[6]));
        let t = &self.taps_r;
        let yr = ((ll[0].tap::<V>(buf, t[0]) + ll[0].tap::<V>(buf, t[1])) - ll[1].tap::<V>(buf, t[2])
            + ll[2].tap::<V>(buf, t[3]))
            - (rl[0].tap::<V>(buf, t[4]) + rl[1].tap::<V>(buf, t[5]) + rl[2].tap::<V>(buf, t[6]));
        let gain: V = const_splat!(ratio <V::Element>: 6 / 10);
        (yl * gain, yr * gain)
    }

    /// [`tick_p`](Self::tick_p) under the default policy.
    #[inline(always)]
    #[may_panic]
    pub fn tick(&mut self, buf: &mut [V::Element], x: V) -> (V, V) {
        self.tick_p::<DefaultAudioPolicy>(buf, x)
    }

    /// Clears the plate's state. The caller zeroes the buffer.
    #[inline(always)]
    pub fn reset(&mut self) {
        for l in self
            .input
            .iter_mut()
            .chain(self.l_lines.iter_mut())
            .chain(self.r_lines.iter_mut())
        {
            l.rewind();
        }
        self.predelay.rewind();
        self.l_mod.line.rewind();
        self.r_mod.line.rewind();
        (self.bw, self.dl, self.dr, self.lfo) = (V::ZERO, V::ZERO, V::ZERO, (V::ONE, V::ZERO));
    }
}

/// [`Plate`] with its buffer allocated.
#[cfg(feature = "alloc")]
pub struct OwnedPlate<V: FloatVectorWithBits> {
    /// The plate. Its delay memory is the allocated buffer.
    pub plate: Plate<V>,
    buf: alloc::vec::Vec<V::Element>,
}

#[cfg(feature = "alloc")]
#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> OwnedPlate<V>
where
    <V::Bits as GenericVector>::Element: NumCast + ToPrimitive,
{
    /// Allocates a zeroed buffer for `plate`.
    #[inline(always)]
    #[may_panic]
    pub fn new(plate: Plate<V>) -> Self {
        let buf = alloc::vec![V::Element::ZERO; plate.buffer_len()];
        Self { plate, buf }
    }

    /// One sample, mono in and stereo out: [`Plate::tick`] in the owned buffer.
    // Runs the checked tick: `plate` is public, so the buffer may no longer fit it.
    #[inline(always)]
    #[may_panic]
    pub fn tick(&mut self, x: V) -> (V, V) {
        self.plate.tick(&mut self.buf, x)
    }

    /// Clears the plate and zeroes its buffer.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.plate.reset();
        self.buf.fill(V::Element::ZERO);
    }
}
