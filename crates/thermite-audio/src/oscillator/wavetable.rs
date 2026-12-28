//! Band-limited wavetable oscillators.
//!
//! A [`Wavetable`] holds one single-cycle wave per transposition: every `2^(1 /
//! tables_per_octave)` from a minimum to a maximum pitch, each with the partials below
//! 22 kHz (faded out from 20 kHz) and at least 4x oversampled. Oscillators read the
//! two tables bracketing their frequency and crossfade, so they stay band-limited at
//! any pitch. Lanes are voices with their own frequencies: each lane finds its own
//! table pair (a branchless binary search by gather) and reads it by gather, through
//! a [`WavetableRef`] (plain slices, no allocation). Building tables needs `alloc`.

use num_traits::{NumCast, ToPrimitive};
use thermite::const_splat;
use thermite::element::FloatElementWithBits;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::node::Node;

/// Niemitalo's optimal 4-point, 4th-order interpolator for 4x oversampled data
/// ("Polynomial Interpolators for High-Quality Resampling of Oversampled Audio", 2001):
/// between `a1` and `a2` at `x` in
/// 0...1, with `a0` and `a3` the neighbors.
#[inline(always)]
#[thermite::no_panic]
pub fn optimal4x44<V: FloatVector>(a0: V, a1: V, a2: V, a3: V, x: V) -> V {
    let z = x - V::HALF;
    let even1 = a2 + a1;
    let odd1 = a2 - a1;
    let even2 = a3 + a0;
    let odd2 = a3 - a0;
    let k: [V; 10] = [
        const_splat!(ratio <V::Element>: 4656725512077848 / 10000000000000000),
        const_splat!(ratio <V::Element>: 3432729708429672 / 100000000000000000),
        const_splat!(ratio <V::Element>: 5374383075356016 / 10000000000000000),
        const_splat!(ratio <V::Element>: 1542946255730746 / 10000000000000000),
        const_splat!(ratio <V::Element>: -25194210134021744 / 100000000000000000),
        const_splat!(ratio <V::Element>: 2519474493593906 / 10000000000000000),
        const_splat!(ratio <V::Element>: -46896069955075126 / 100000000000000000),
        const_splat!(ratio <V::Element>: 15578800670302476 / 100000000000000000),
        const_splat!(ratio <V::Element>: 986988334359864 / 100000000000000000),
        const_splat!(ratio <V::Element>: -989340017126506 / 100000000000000000),
    ];
    let c0 = even1 * k[0] + even2 * k[1];
    let c1 = odd1 * k[2] + odd2 * k[3];
    let c2 = even1 * k[4] + even2 * k[5];
    let c3 = odd1 * k[6] + odd2 * k[7];
    let c4 = even1 * k[8] + even2 * k[9];
    (((c4 * z + c3) * z + c2) * z + c1) * z + c0
}

/// A borrowed wavetable: all the tables in one slice, with per-table metadata as
/// lane-gatherable values. Built by [`Wavetable`], or from slices laid out the same
/// way through [`new`](Self::new), which checks the layout once so that
/// [`read`](Self::read) can gather without bounds checks.
#[derive(Debug, Clone, Copy)]
pub struct WavetableRef<'a, E> {
    /// Each table's pitch in Hz, increasing (at least 3 tables).
    pitch: &'a [E],
    /// `pitch[..=pitch.len() - 3]` padded with infinities to a power of two: the
    /// binary search's domain.
    search: &'a [E],
    /// Each table's first element in `data`.
    base: &'a [E],
    /// Each table's length (a power of two).
    len: &'a [E],
    /// The tables, back to back.
    data: &'a [E],
}

#[thermite::no_panic_all]
impl<'a, E: FloatElement> WavetableRef<'a, E> {
    /// Tables from slices laid out as [`Wavetable`] builds them: `pitch` (Hz,
    /// increasing), `search` (`pitch[..=pitch.len() - 3]` padded with infinities to a
    /// power of two), and per table its first element `base` and length `len` in `data`.
    ///
    /// `None` unless there are at least three tables with one `base` and `len` each,
    /// `search` is not empty, every `len` is a whole power of two, every table lies
    /// inside `data`, and every count involved is small enough for `E` to hold exactly.
    /// The pitches' order is not checked: it decides which table is read, not whether
    /// the read is in bounds.
    pub fn new(pitch: &'a [E], search: &'a [E], base: &'a [E], len: &'a [E], data: &'a [E]) -> Option<Self>
    where
        E: ToPrimitive,
    {
        let tables = pitch.len();
        let exact = |n: usize| (n as thermite::LargeUInt) < E::MAX_LARGE_UINT;
        if tables < 3 || base.len() != tables || len.len() != tables {
            return None;
        }
        if search.is_empty() || !exact(search.len()) || !exact(tables) || !exact(data.len()) {
            return None;
        }
        for (&b, &l) in base.iter().zip(len) {
            let (start, n) = (b.to_usize()?, l.to_usize()?);
            if !exact(start) || !exact(n) || !n.is_power_of_two() || start.checked_add(n)? > data.len() {
                return None;
            }
            // Whole numbers, so the lane casts in `read` recover them.
            if E::from_int(start as thermite::LargeInt) != b || E::from_int(n as thermite::LargeInt) != l {
                return None;
            }
        }
        Some(Self { pitch, search, base, len, data })
    }

    /// [`new`](Self::new) without the checks.
    ///
    /// # Safety
    ///
    /// The slices satisfy everything [`new`](Self::new) checks.
    #[inline(always)]
    pub const unsafe fn new_unchecked(pitch: &'a [E], search: &'a [E], base: &'a [E], len: &'a [E], data: &'a [E]) -> Self {
        Self { pitch, search, base, len, data }
    }

    /// Each table's pitch in Hz.
    #[inline(always)]
    pub fn pitch(&self) -> &'a [E] {
        self.pitch
    }

    /// Number of tables.
    #[inline(always)]
    pub fn tables(&self) -> usize {
        self.pitch.len()
    }

    /// Table `i`'s samples.
    #[inline(always)]
    #[may_panic]
    pub fn table(&self, i: usize) -> &'a [E]
    where
        E: ToPrimitive,
    {
        let base = self.base[i].to_usize().expect("table offset");
        let len = self.len[i].to_usize().expect("table length");
        &self.data[base..base + len]
    }
}

#[thermite::no_panic_all]
impl<E: FloatElementWithBits> WavetableRef<'_, E> {
    /// Reads table `t` (per lane) at `phase` in 0...1 with [`optimal4x44`].
    ///
    /// # Safety
    ///
    /// Every lane of `t` is below [`tables`](Self::tables).
    #[inline(always)]
    unsafe fn at<V>(&self, t: V::Bits, phase: V) -> V
    where
        V: FloatVectorWithBits<Element = E>,
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        let gather = <V::Bits as VectorIndices<V>>::gather_ptr;
        // SAFETY: `len` and `base` hold one entry per table (`new`), and `t` is a table.
        let (len, base) = unsafe { (gather(self.len.as_ptr(), t), gather(self.base.as_ptr(), t).cast::<V::Bits>()) };
        let p = len * phase;
        let i1f = p.trunc();
        let w = p - i1f;
        let one = V::Bits::splat(thermite_dsp::math::int(1));
        let mask = len.cast::<V::Bits>() - one;
        let i1 = i1f.cast::<V::Bits>();
        let i0 = (i1 - one) & mask;
        let i1 = i1 & mask;
        let i2 = (i1 + one) & mask;
        let i3 = (i2 + one) & mask;
        let d = self.data.as_ptr();
        // SAFETY: each index is `base + (i & (len - 1))` with `len` a power of two, so it
        // lies in `base..base + len`, which `new` checked is inside `data`. The mask holds
        // whatever `phase` is, including not a number.
        unsafe { optimal4x44(gather(d, base + i0), gather(d, base + i1), gather(d, base + i2), gather(d, base + i3), w) }
    }

    /// The table pair for `frequency` (per lane): the largest `t <= tables - 3` with
    /// `pitch[t] <= frequency` (0 below the lowest), by binary search.
    #[inline(always)]
    fn table_index<V>(&self, frequency: V) -> V
    where
        V: FloatVectorWithBits<Element = E>,
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        let mut t = V::ZERO;
        let mut step = self.search.len() / 2;
        while step > 0 {
            let c = t + V::splat(E::from_int(step as thermite::LargeInt));
            // SAFETY: the steps are the halvings of `search.len()`, whose sum is at most
            // `search.len() - 1`, and `new` checked that count is exact in `E`, so `c` is
            // a whole index inside `search`.
            let probe = unsafe { <V::Bits as VectorIndices<V>>::gather_ptr(self.search.as_ptr(), c.cast::<V::Bits>()) };
            let le = probe.cmp_le(frequency);
            t = le.select(c, t);
            step /= 2;
        }
        t
    }

    /// The wave at `frequency` (Hz, `>= 0`) and `phase` (0...1), per lane: with `t` the
    /// table pair and `w = clamp01((f - pitch[t]) / (pitch[t + 1] - pitch[t]))`,
    /// `(1 - w) at(t + 1) + w at(t + 2)`. Table `t + 1` is
    /// still band-limited at frequencies up to its own pitch.
    #[inline(always)]
    pub fn read<V>(&self, frequency: V, phase: V) -> V
    where
        V: FloatVectorWithBits<Element = E>,
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        // The search's padding is infinite, so only an infinite `frequency` lands on
        // it. The clamp keeps that lane on the last table pair.
        let last = V::splat(E::from_int((self.pitch.len() - 3) as thermite::LargeInt));
        let t = self.table_index(frequency).min(last);
        let ti = t.cast::<V::Bits>();
        let one = V::Bits::splat(thermite_dsp::math::int(1));
        // SAFETY: `ti <= tables - 3` by the clamp, and there are at least three tables
        // (`new`), so `ti`, `ti + 1` and `ti + 2` are all tables.
        unsafe {
            let gather = <V::Bits as VectorIndices<V>>::gather_ptr;
            let p0 = gather(self.pitch.as_ptr(), ti);
            let p1 = gather(self.pitch.as_ptr(), ti + one);
            let w = ((frequency - p0) / (p1 - p0)).clamp(V::ZERO, V::ONE);
            (V::ONE - w) * self.at(ti + one, phase) + w * self.at(ti + one + one, phase)
        }
    }
}

/// Owned wavetables (feature `alloc`).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct Wavetable<E> {
    pitch: alloc::vec::Vec<E>,
    search: alloc::vec::Vec<E>,
    base: alloc::vec::Vec<E>,
    len: alloc::vec::Vec<E>,
    data: alloc::vec::Vec<E>,
}

#[cfg(feature = "alloc")]
impl<E: FloatElementWithBits + ToPrimitive> Wavetable<E> {
    /// Tables from `min_pitch` to `max_pitch` Hz, `tables_per_octave` per octave, with
    /// partial `i` (1, 2, ...) at phase `phase(i)` (cycles) and amplitude
    /// `amplitude(pitch, i)`. A table at pitch `p` holds
    /// partials `i <= floor(22000 / p)`, each times `smooth5(clamp01((22000 - i p) /
    /// 2000))`, over `clamp(32, 8192, next_pow2(4 harmonics))` samples:
    ///
    /// ```math
    /// w[k] = \sum_i a_i \sin\left(2\pi \left(\frac{i k}{N} + \phi_i\right)\right),
    /// ```
    ///
    /// the imaginary part of an inverse FFT of `a_i e^{2 pi j phi_i}`, here summed
    /// directly (init-time, `N` times the partial count per table). All tables share one
    /// scale so the largest magnitude is 1. Pitches step by repeated multiplication in
    /// `E`. `V` evaluates the sines.
    ///
    /// # Panics
    ///
    /// If `min_pitch` or `tables_per_octave` is not positive, `max_pitch` is not finite,
    /// fewer than three tables result, or the tables together are too large for `E` to
    /// index exactly.
    // RULE ZERO: init-time. Its own vector work is one `exp2`, the per-table sums go
    // through `make_wave`, whose twiddle loop is dispatched.
    pub fn new<V>(
        min_pitch: E,
        max_pitch: E,
        tables_per_octave: E,
        phase: impl Fn(u32) -> E,
        amplitude: impl Fn(E, u32) -> E,
    ) -> Self
    where
        V: thermite::math::TranscendentalMath<Element = E> + thermite::math::RealMath,
    {
        use alloc::vec::Vec;
        let factor = (V::ONE / V::splat(tables_per_octave)).exp2().extract::<0>();
        // Every round then raises the pitch, up to a finite end.
        assert!(
            min_pitch > E::ZERO && max_pitch - max_pitch == E::ZERO && factor > E::ONE,
            "pitches and tables per octave must be positive and finite"
        );
        let (mut pitch, mut base, mut len, mut data) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut p = min_pitch;
        while p <= max_pitch {
            let start = data.len();
            make_wave::<E, V>(p, &phase, &amplitude, &mut data);
            pitch.push(p);
            base.push(E::from_int(start as thermite::LargeInt));
            len.push(E::from_int((data.len() - start) as thermite::LargeInt));
            p = p * factor;
        }
        assert!(pitch.len() >= 3, "a wavetable needs at least three tables");
        let peak = data.iter().fold(E::ZERO, |m, &x| {
            let a = if x < E::ZERO { -x } else { x };
            if a > m { a } else { m }
        });
        if peak > E::ZERO {
            let z = E::ONE / peak;
            for x in &mut data {
                *x = *x * z;
            }
        }
        let searchable = pitch.len() - 2;
        let mut search: Vec<E> = pitch[..searchable].to_vec();
        search.resize(searchable.next_power_of_two(), V::INFINITY.extract::<0>());
        // `view` relies on this: the same checks `WavetableRef::new` makes.
        assert!(
            WavetableRef::new(&pitch, &search, &base, &len, &data).is_some(),
            "wavetable too large for this element type"
        );
        Self {
            pitch,
            search,
            base,
            len,
            data,
        }
    }

    /// The tables as slices.
    #[inline(always)]
    pub fn view(&self) -> WavetableRef<'_, E> {
        // SAFETY: `new` checked exactly this layout, and nothing changes it afterwards.
        unsafe { WavetableRef::new_unchecked(&self.pitch, &self.search, &self.base, &self.len, &self.data) }
    }

    /// Saw: partials `1 / i`, even partials shifted half a cycle.
    // RULE ZERO: only names `V` and forwards to `new`.
    pub fn saw<V:thermite::math::TranscendentalMath<Element = E> + thermite::math::RealMath>() -> Self {
        Self::standard::<V>(
            |i| if i & 1 == 1 { E::ZERO } else { half::<E>() },
            |_, i| E::ONE / int::<E>(i),
        )
    }

    /// Square: odd partials `1 / i`.
    // RULE ZERO: only names `V` and forwards to `new`.
    pub fn square<V:thermite::math::TranscendentalMath<Element = E> + thermite::math::RealMath>() -> Self {
        Self::standard::<V>(
            |_| E::ZERO,
            |_, i| if i & 1 == 1 { E::ONE / int::<E>(i) } else { E::ZERO },
        )
    }

    /// Triangle: odd partials `1 / i^2`, every other one shifted half a
    /// cycle.
    // RULE ZERO: only names `V` and forwards to `new`.
    pub fn triangle<V:thermite::math::TranscendentalMath<Element = E> + thermite::math::RealMath>() -> Self {
        Self::standard::<V>(
            |i| if i & 3 == 3 { half::<E>() } else { E::ZERO },
            |_, i| if i & 1 == 1 { E::ONE / int::<E>(i * i) } else { E::ZERO },
        )
    }

    /// Organ: partial `i = j 2^z` (odd `j`) at `1 / (i + j^3)`, phased to
    /// interpolate with the saw, triangle and soft saw tables.
    // RULE ZERO: only names `V` and forwards to `new`.
    pub fn organ<V:thermite::math::TranscendentalMath<Element = E> + thermite::math::RealMath>() -> Self {
        Self::standard::<V>(soft_phase::<E>, |_, i| {
            let j = i >> i.trailing_zeros();
            // As floats: `j^3` passes the integers `f32` holds exactly.
            let j = int::<E>(j);
            E::ONE / (int::<E>(i) + j * j * j)
        })
    }

    /// Soft saw: partials `1 / i^2`, phased like the organ table.
    // RULE ZERO: only names `V` and forwards to `new`.
    pub fn soft_saw<V:thermite::math::TranscendentalMath<Element = E> + thermite::math::RealMath>() -> Self {
        Self::standard::<V>(soft_phase::<E>, |_, i| E::ONE / int::<E>(i * i))
    }

    /// Hammond: partials 1, 2, 3 at 1, `i = j 2^z` with `j` 1 or 3 at
    /// `1 / (z + 1)^2`, `j = 9` at a fifth of that, others silent.
    // RULE ZERO: only names `V` and forwards to `new`.
    pub fn hammond<V:thermite::math::TranscendentalMath<Element = E> + thermite::math::RealMath>() -> Self {
        Self::standard::<V>(
            |_| E::ZERO,
            |_, i| {
                let z = i.trailing_zeros();
                let j = i >> z;
                let f = E::ONE / int::<E>((z + 1) * (z + 1));
                match (i, j) {
                    (1..=3, _) => E::ONE,
                    (_, 1 | 3) => f,
                    (_, 9) => f * const { E::ConstRatio::<1, 5>::VALUE },
                    _ => E::ZERO,
                }
            },
        )
    }

    /// The standard range: 20 Hz to 20 kHz, 4 tables per octave.
    // RULE ZERO: only names `V` and forwards to `new`.
    fn standard<V:thermite::math::TranscendentalMath<Element = E> + thermite::math::RealMath>(
        phase: impl Fn(u32) -> E,
        amplitude: impl Fn(E, u32) -> E,
    ) -> Self {
        Self::new::<V>(
            const { E::ConstInt::<20>::VALUE },
            const { E::ConstInt::<20_000>::VALUE },
            const { E::ConstInt::<4>::VALUE },
            phase,
            amplitude,
        )
    }
}

#[cfg(feature = "alloc")]
#[inline(always)]
#[thermite::no_panic]
fn half<E: FloatElement>() -> E {
    const { E::ConstRatio::<1, 2>::VALUE }
}

#[cfg(feature = "alloc")]
#[inline(always)]
#[thermite::no_panic]
fn int<E: FloatElement>(i: u32) -> E {
    E::from_int(i as thermite::LargeInt)
}

/// Phases of the organ and soft saw tables.
#[cfg(feature = "alloc")]
#[thermite::no_panic]
fn soft_phase<E: FloatElement>(i: u32) -> E {
    if i & 3 == 3 || i & 1 == 0 { half::<E>() } else { E::ZERO }
}

/// Twiddles `sin` / `cos` of `2 pi m / n`, `n = sin.len()`.
#[cfg(feature = "alloc")]
#[thermite::dispatch(V, outline)]
fn twiddles<V: thermite::math::TranscendentalMath + thermite::math::RealMath>(
    inv_n: V::Element,
    sin: &mut [V::Element],
    cos: &mut [V::Element],
) {
    for m in 0..sin.len() {
        let (s, c) = V::splat(V::Element::from_int(2 * m as thermite::LargeInt) * inv_n).sincos_pi();
        (sin[m], cos[m]) = (s.extract::<0>(), c.extract::<0>());
    }
}

/// Samples in the largest table, a power of two.
#[cfg(feature = "alloc")]
const MAX_TABLE: usize = 8192;

/// Appends one table at `pitch` Hz, by direct sum.
#[cfg(feature = "alloc")]
// RULE ZERO: init-time. The twiddle loop is dispatched (`twiddles`), the rest is a few
// splat-extract calls per harmonic plus scalar sums. The `impl Fn` arguments are
// scalar callbacks.
fn make_wave<E, V>(pitch: E, phase: &impl Fn(u32) -> E, amplitude: &impl Fn(E, u32) -> E, data: &mut alloc::vec::Vec<E>)
where
    E: FloatElementWithBits + ToPrimitive,
    V: thermite::math::TranscendentalMath<Element = E> + thermite::math::RealMath,
{
    let max_f = const { E::ConstInt::<22_000>::VALUE };
    let fade_f = const { E::ConstInt::<20_000>::VALUE };
    // At most a quarter of the largest table (a pitch under 10.7 Hz), so every table is 4x
    // oversampled.
    let harmonics = (max_f / pitch).to_usize().expect("positive pitch").min(MAX_TABLE / 4);
    let n = (4 * harmonics).next_power_of_two().clamp(32, MAX_TABLE);
    let start = data.len();
    data.resize(start + n, E::ZERO);
    let wave = &mut data[start..];
    let inv_n = E::ONE / E::from_int(n as thermite::LargeInt);
    // Twiddles sin / cos of 2 pi m / n.
    let mut sin = alloc::vec![E::ZERO; n];
    let mut cos = alloc::vec![E::ZERO; n];
    twiddles::<V>(inv_n, &mut sin, &mut cos);
    for i in 1..=harmonics {
        let f = pitch * E::from_int(i as thermite::LargeInt);
        let fade = thermite_dsp::math::delerp(V::splat(max_f), V::splat(fade_f), V::splat(f))
            .clamp(V::ZERO, V::ONE)
            .smoothstep::<3>(None)
            .extract::<0>();
        let w = amplitude(pitch, i as u32) * fade;
        if w <= E::ZERO {
            continue;
        }
        let (sp, cp) = V::splat(phase(i as u32) + phase(i as u32)).sincos_pi();
        // a sin(2 pi (i k / n + phi)) = (a cos phi) sin(2 pi i k / n) + (a sin phi) cos(...).
        let (a, b) = (w * cp.extract::<0>(), w * sp.extract::<0>());
        for k in 0..n {
            let m = (i * k) & (n - 1);
            wave[k] = wave[k] + a * sin[m] + b * cos[m];
        }
    }
}

/// Band-limited wavetable oscillator. The input is the frequency in Hz per lane. The
/// phase advances first, then the output is the table read at `|hz|` and the new phase.
/// The initial phase is an argument.
#[derive(Debug, Clone, Copy)]
pub struct WaveSynth<'a, V: GenericVector> {
    /// The tables read, shared by every lane.
    pub table: WavetableRef<'a, V::Element>,
    phase: V,
    sample_duration: V,
    phase0: V,
}

#[thermite::no_panic_all]
impl<'a, V: FloatVector> WaveSynth<'a, V> {
    /// An oscillator reading `table` at sample rate `sample_rate` Hz, from initial
    /// `phase` (cycles).
    #[inline(always)]
    pub fn new(table: WavetableRef<'a, V::Element>, sample_rate: V, phase: V) -> Self {
        Self {
            table,
            phase,
            sample_duration: V::ONE / sample_rate,
            phase0: phase,
        }
    }

    /// The phase after the last tick, 0...1.
    #[inline(always)]
    pub fn phase(&self) -> V {
        self.phase
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Node<V> for WaveSynth<'_, V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    // phase -> FMA, floor, sub. The table reads hang off it.
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 40;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        let p = hz.mul_adde(self.sample_duration, self.phase);
        self.phase = p - p.floor();
        self.table.read(hz.abs(), self.phase)
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.phase = self.phase0;
    }
}

/// Wavetable oscillator driven by its phase: the input is the
/// phase (any real, wrapped to 0...1) and the frequency for the table choice is
/// inferred from the change in phase since the last sample (the smallest of `|p -
/// prev|`, `|p - 1 - prev|`, `|p + 1 - prev|` cycles, so at most Nyquist). On the first
/// sample it is taken as Nyquist.
#[derive(Debug, Clone, Copy)]
pub struct PhaseSynth<'a, V: GenericVector> {
    /// The tables read, shared by every lane.
    pub table: WavetableRef<'a, V::Element>,
    prev: V,
    ready: bool,
    sample_rate: V,
}

#[thermite::no_panic_all]
impl<'a, V: FloatVector> PhaseSynth<'a, V> {
    /// An oscillator reading `table` at sample rate `sample_rate` Hz.
    #[inline(always)]
    pub fn new(table: WavetableRef<'a, V::Element>, sample_rate: V) -> Self {
        Self {
            table,
            prev: V::ZERO,
            ready: false,
            sample_rate,
        }
    }

    /// Forgets the previous phase.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.ready = false;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Node<V> for PhaseSynth<'_, V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 40;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, phase: V) -> V {
        let p = phase - phase.floor();
        let delta = if self.ready {
            let d = p - self.prev;
            d.abs().min((d - V::ONE).abs().min((d + V::ONE).abs()))
        } else {
            self.ready = true;
            V::HALF
        };
        self.prev = p;
        self.table.read(delta * self.sample_rate, p)
    }

    #[inline(always)]
    fn reset(&mut self) {
        PhaseSynth::reset(self);
    }
}

/// Band-limited pulse wave: a saw [`WaveSynth`] minus a saw
/// [`PhaseSynth`] at the phase shifted by the per-lane duty cycle `width` (0...1).
/// `table` should be a saw table ([`Wavetable::saw`]).
#[derive(Debug, Clone, Copy)]
pub struct PulseWave<'a, V: GenericVector> {
    saw: WaveSynth<'a, V>,
    shifted: PhaseSynth<'a, V>,
    /// Duty cycle per lane, 0...1.
    pub width: V,
}

#[thermite::no_panic_all]
impl<'a, V: FloatVector> PulseWave<'a, V> {
    /// A pulse reading the saw `table` at sample rate `sample_rate` Hz, from initial
    /// `phase` (cycles), with duty cycle `width`.
    #[inline(always)]
    pub fn new(table: WavetableRef<'a, V::Element>, sample_rate: V, phase: V, width: V) -> Self {
        Self {
            saw: WaveSynth::new(table, sample_rate, phase),
            shifted: PhaseSynth::new(table, sample_rate),
            width,
        }
    }

    /// The saw's phase after the last tick, 0...1.
    #[inline(always)]
    pub fn phase(&self) -> V {
        self.saw.phase()
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Node<V> for PulseWave<'_, V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 80;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        let a = self.saw.tick_p::<P>(hz);
        let b = self.shifted.tick_p::<P>(self.saw.phase() + self.width);
        a - b
    }

    #[inline(always)]
    fn reset(&mut self) {
        Node::<V>::reset(&mut self.saw);
        Node::<V>::reset(&mut self.shifted);
    }
}
