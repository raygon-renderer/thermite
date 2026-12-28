//! Procedural value noise for control signals (`ease_noise`, `spline_noise`,
//! `fractal_noise`, `fractal_ease_noise`), with the hashes and the Krull64 generator they
//! draw on.
//!
//! Value noise hashes a pseudorandom value in -1...1 onto every integer of the
//! position axis and interpolates between them: [`spline_noise`] by Catmull-Rom spline
//! through four lattice values (scaled by 1/1.25 into -1...1), [`ease_noise`] by an
//! easing curve between two. The fractal forms sum octaves at doubling frequencies,
//! each weighted by `roughness` times the last, each with its own seed and offset.
//!
//! The scalar functions reproduce fundsp bit for bit (for `f32` and `f64`). The nodes
//! ([`ValueNoise`]) evaluate the same functions per lane at a per-lane position (the
//! node input) and seed, caching each octave's lattice values until the position
//! leaves the cell. The 64-bit hashes then run per changed lane, which is rare for
//! control-rate noise (once per cell, i.e. at the noise frequency).

use num_traits::{NumCast, ToPrimitive};
use thermite::element::FloatElementWithBits;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite::math::RealMath;

use crate::math::spline;
use crate::node::Node;

/// funutd's `hash64a`, "64-bit hash by degski".
#[inline(always)]
pub const fn hash64a(x: u64) -> u64 {
    let x = (x ^ (x >> 32)).wrapping_mul(0xd6e8feb86659fd93);
    let x = (x ^ (x >> 32)).wrapping_mul(0xd6e8feb86659fd93);
    x ^ (x >> 32)
}

/// funutd's `hash64g`, "64-bit hash from Krull64 RNG output stage" (SplitMix64 stages
/// with a final stage from degski's hash).
#[inline(always)]
pub const fn hash64g(x: u64) -> u64 {
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    let x = (x ^ (x >> 31)).wrapping_mul(0xd6e8feb86659fd93);
    x ^ (x >> 32)
}

/// fundsp's `rnd2`: [`hash64g`] as an indexed generator, an `f64` in 0...1.
#[inline(always)]
pub const fn rnd2(x: u64) -> f64 {
    (hash64g(x) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// fundsp's `hash2` (= [`hash64g`]).
#[inline(always)]
pub const fn hash2(x: u64) -> u64 {
    hash64g(x)
}

/// fundsp's `AttoHash`: an FxHasher step per hashed word, finished by [`hash64a`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AttoHash {
    /// The running hash state.
    pub state: u64,
}

impl AttoHash {
    /// A hasher starting from `seed`.
    #[inline(always)]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Hashes `data` into the state.
    #[inline(always)]
    pub const fn hash(self, data: u64) -> Self {
        Self {
            state: (self.state.rotate_left(5) ^ data).wrapping_mul(0x517cc1b727220a95),
        }
    }

    /// The hash in 0...1.
    #[inline(always)]
    pub const fn hash01(self) -> f64 {
        (hash64a(self.state) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The hash in -1...1.
    #[inline(always)]
    pub const fn hash11(self) -> f64 {
        (hash64a(self.state) >> 10) as f64 / (1u64 << 53) as f64 - 1.0
    }
}

/// funutd's Krull64 generator (`Rnd`, 192-bit state), the part fundsp's noise uses: a
/// 128-bit LCG with multiplier `LCG_M65_1` and an odd per-stream increment, output
/// through the [`hash64g`] stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Krull64 {
    lcg0: u64,
    lcg1: u64,
    stream: u64,
}

/// funutd's `LCG_M65_1` (Steele and Vigna 2020), used truncated to 64 bits plus the
/// implicit `2^64` term.
const LCG_M65_1: u128 = 0x1df77a66a374e300d;

#[thermite::no_panic_all]
impl Krull64 {
    /// funutd's `Rnd::from_u64`: stream `seed`, position 0 (state `!seed`).
    #[inline(always)]
    pub const fn from_u64(seed: u64) -> Self {
        Self {
            lcg0: !seed,
            lcg1: 0,
            stream: seed,
        }
    }

    /// The next 64-bit output (`Rnd::step`).
    #[inline(always)]
    pub const fn u64(&mut self) -> u64 {
        let mul = LCG_M65_1 as u64;
        let lcg = (self.lcg0 as u128)
            .wrapping_mul(mul as u128)
            .wrapping_add(((self.stream as u128) << 1) | 1);
        self.lcg1 = ((lcg >> 64) as u64)
            .wrapping_add(self.lcg1.wrapping_mul(mul))
            .wrapping_add(self.lcg0);
        self.lcg0 = lcg as u64;
        hash64g(self.lcg1)
    }

    /// The next `f32` in 0...1 (`Rnd::f32`: the output over `2^64`, in `f32`).
    #[inline(always)]
    pub fn f32(&mut self) -> f32 {
        (self.u64() as f32) / ((1u128 << 64) as f32)
    }

    /// The next `f64` in 0...1 (`Rnd::f64`).
    #[inline(always)]
    pub fn f64(&mut self) -> f64 {
        (self.u64() as f64) / ((1u128 << 64) as f64)
    }
}

/// An easing curve for [`ease_noise`]: `interpolate` blends lattice values `y1` (at
/// `t = 0`) and `y2` (at `t = 1`). Curves on 0...1 implement it as `ease(t).mix(y1,
/// y2)`. A pair `(rise, fall)` uses `rise` where `y2 >= y1` and `fall` elsewhere,
/// as fundsp's `SegmentInterpolator`.
pub trait Ease<V> {
    /// The blend of `y1` and `y2` at `t` in 0...1.
    fn interpolate(&self, y1: V, y2: V, t: V) -> V;
}

macro_rules! ease_curve {
    ($($(#[$doc:meta])* $name:ident => $f:expr;)*) => {$(
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, Default)]
        pub struct $name;

        #[thermite::no_panic_all]
        impl<V: RealMath> Ease<V> for $name {
            #[inline(always)]
            fn interpolate(&self, y1: V, y2: V, t: V) -> V {
                $f(t).mix(y1, y2)
            }
        }
    )*};
}

#[inline(always)]
#[thermite::no_panic]
fn identity<V>(t: V) -> V {
    t
}

/// 3rd-degree smoothstep, `(3 - 2x) x^2`, on 0...1.
#[inline(always)]
#[thermite::no_panic]
fn smooth3<V: RealMath>(x: V) -> V {
    x.smoothstep::<2>(None)
}

/// 5th-degree smoothstep on 0...1.
#[inline(always)]
#[thermite::no_panic]
fn smooth5<V: RealMath>(x: V) -> V {
    x.smoothstep::<3>(None)
}

/// 7th-degree smoothstep on 0...1.
#[inline(always)]
#[thermite::no_panic]
fn smooth7<V: RealMath>(x: V) -> V {
    x.smoothstep::<4>(None)
}

/// 9th-degree smoothstep on 0...1.
#[inline(always)]
#[thermite::no_panic]
fn smooth9<V: RealMath>(x: V) -> V {
    x.smoothstep::<5>(None)
}

/// Quarter-circle ease sloping upwards, `1 - sqrt(1 - x^2)`, the inverse of [`downarc`].
#[inline(always)]
#[thermite::no_panic]
fn uparc<V: FloatVector>(x: V) -> V {
    V::ONE - x.nmul_adde(x, V::ONE).max(V::ZERO).sqrt()
}

/// Quarter-circle ease sloping downwards, `sqrt((2 - x) x)`, the inverse of [`uparc`].
#[inline(always)]
#[thermite::no_panic]
fn downarc<V: FloatVector>(x: V) -> V {
    ((V::TWO - x) * x).max(V::ZERO).sqrt()
}

/// Quarter-wave sine ease on 0...1, `sin(pi x / 2)`.
#[inline(always)]
#[thermite::no_panic]
fn sine_ease<V: RealMath>(x: V) -> V {
    (x * V::HALF).sin_pi()
}

ease_curve! {
    /// Linear interpolation.
    Linear => identity;
    /// 3rd-degree smoothstep, `(3 - 2t) t^2`.
    Smooth3 => smooth3;
    /// 5th-degree smoothstep (smootherstep), `((6t - 15) t + 10) t^3`.
    Smooth5 => smooth5;
    /// 7th-degree smoothstep.
    Smooth7 => smooth7;
    /// 9th-degree smoothstep.
    Smooth9 => smooth9;
    /// Quarter-wave sine, `sin(pi t / 2)`.
    SineEase => sine_ease;
    /// Quarter-circle `1 - sqrt(1 - t^2)`.
    UpArc => uparc;
    /// Quarter-circle `sqrt((2 - t) t)`, the inverse of [`UpArc`].
    DownArc => downarc;
}

impl<V: FloatVector, R: Ease<V>, F: Ease<V>> Ease<V> for (R, F) {
    #[inline(always)]
    fn interpolate(&self, y1: V, y2: V, t: V) -> V {
        y2.cmp_ge(y1)
            .select(self.0.interpolate(y1, y2, t), self.1.interpolate(y1, y2, t))
    }
}

/// The lattice value at integer `i` for `seed`, as `E`: `AttoHash::new(seed).hash(i).hash11()`.
/// fundsp defines the hashed values (`hash11`, `rnd2`, `Rnd::f32`) in `f64` / `f32` and
/// rounds them to the element once. Converting the same way keeps `f32` lanes bit-exact
/// with fundsp (a direct `E` computation would round a 54-bit integer twice).
#[inline(always)]
#[thermite::no_panic]
fn point<E: FloatElementWithBits>(seed: u64, i: i64) -> E {
    E::from_f64(AttoHash::new(seed).hash(i as u64).hash11())
}

/// `x` floored, as the integer cell index fundsp takes with `to_i64`. Cell 0 for a position
/// outside `i64`: a NaN or infinite one still gives NaN through its fraction.
#[inline(always)]
#[thermite::no_panic]
fn cell<E: FloatElement + ToPrimitive>(fx: E) -> i64 {
    match fx.to_i64() {
        Some(i) => i,
        None => 0,
    }
}

/// fundsp's `spline` in fundsp's operation order (no fused multiply-adds).
#[inline(always)]
#[thermite::no_panic]
fn spline_e<E: FloatElement>(y0: E, y1: E, y2: E, y3: E, x: E) -> E {
    let (two, three, four, five) = (
        const { E::ConstInt::<2>::VALUE },
        const { E::ConstInt::<3>::VALUE },
        const { E::ConstInt::<4>::VALUE },
        const { E::ConstInt::<5>::VALUE },
    );
    y1 + x
        * const { E::ConstRatio::<1, 2>::VALUE }
        * (y2 - y0 + x * (two * y0 - five * y1 + four * y2 - y3 + x * (three * (y1 - y2) + y3 - y0)))
}

/// fundsp's `spline_noise`: 1-D value noise in -1...1 with frequency 1, a Catmull-Rom
/// spline through hashed lattice values, the lattice offset by `rnd2(seed)`.
pub fn spline_noise<E: FloatElementWithBits + ToPrimitive>(seed: u64, x: E) -> E {
    let x = x + E::from_f64(rnd2(seed));
    let fx = E::floor(x);
    let dx = x - fx;
    let ix = cell(fx);
    let y = [ix.wrapping_sub(1), ix, ix.wrapping_add(1), ix.wrapping_add(2)].map(|i| point::<E>(seed, i));
    // fundsp's `1 / 1.25`: the same single rounding of 0.8.
    spline_e(y[0], y[1], y[2], y[3], dx) * const { E::ConstRatio::<4, 5>::VALUE }
}

/// fundsp's `ease_noise` with an easing curve: 1-D value noise in -1...1 with frequency
/// 1, `ease.interpolate(y_i, y_{i+1}, frac(x))`. The curve runs on lane 0 of `V`.
#[inline(always)]
pub fn ease_noise<V: FloatVector, Z: Ease<V>>(ease: &Z, seed: u64, x: V::Element) -> V::Element
where
    V::Element: FloatElementWithBits + ToPrimitive,
{
    let fx = <V::Element as FloatElement>::floor(x);
    let dx = x - fx;
    let ix = cell(fx);
    let (y1, y2) = (
        point::<V::Element>(seed, ix),
        point::<V::Element>(seed, ix.wrapping_add(1)),
    );
    ease.interpolate(V::splat(y1), V::splat(y2), V::splat(dx))
        .extract::<0>()
}

/// fundsp's `fractal_noise`: `octaves > 0` octaves of [`spline_noise`], octave `k` at
/// frequency `2^k` with weight `roughness^k` and its own offset and seed from a
/// [`Krull64`] seeded by `seed`, normalized by the total weight.
pub fn fractal_noise<E: FloatElementWithBits + ToPrimitive>(seed: u64, octaves: usize, roughness: E, x: E) -> E {
    assert!(octaves > 0, "at least one octave");
    let (mut weight, mut total, mut frequency, mut result) = (E::ONE, E::ZERO, E::ONE, E::ZERO);
    let mut rnd = Krull64::from_u64(seed);
    for _ in 0..octaves {
        let octave_x = x * frequency + E::from_f64(rnd.f32() as f64);
        result = result + weight * spline_noise(rnd.u64(), octave_x);
        total = total + weight;
        weight = weight * roughness;
        frequency = frequency * const { E::ConstInt::<2>::VALUE };
    }
    result / total
}

/// fundsp's `fractal_ease_noise`: [`fractal_noise`] over [`ease_noise`].
#[inline(always)]
pub fn fractal_ease_noise<V: FloatVector, Z: Ease<V>>(
    ease: &Z,
    seed: u64,
    octaves: usize,
    roughness: V::Element,
    x: V::Element,
) -> V::Element
where
    V::Element: FloatElementWithBits + ToPrimitive,
{
    assert!(octaves > 0, "at least one octave");
    let (one, zero) = (V::Element::ONE, V::Element::ZERO);
    let (mut weight, mut total, mut frequency, mut result) = (one, zero, one, zero);
    let mut rnd = Krull64::from_u64(seed);
    for _ in 0..octaves {
        let octave_x = x * frequency + V::Element::from_f64(rnd.f32() as f64);
        result = result + weight * ease_noise::<V, Z>(ease, rnd.u64(), octave_x);
        total = total + weight;
        weight = weight * roughness;
        frequency = frequency + frequency;
    }
    result / total
}

/// How a [`ValueNoise`] interpolates its lattice: [`Spline`] (fundsp's `spline_noise`)
/// or an [`Ease`] curve in [`Eased`] (fundsp's `ease_noise`).
pub trait Interpolation<V> {
    /// Whether the lattice is offset by `rnd2(seed)` and four values are used (spline)
    /// rather than two.
    const SPLINE: bool;

    /// The value at fraction `t` of the cell, from lattice values `y` at `i - 1 ..= i +
    /// 2` (only `y[1]` and `y[2]` for two-point forms).
    fn interpolate(&self, y: &[V; 4], t: V) -> V;
}

/// Catmull-Rom spline interpolation scaled by 1/1.25, fundsp's `spline_noise`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Spline;

#[thermite::no_panic_all]
impl<V: FloatVector> Interpolation<V> for Spline {
    const SPLINE: bool = true;

    #[inline(always)]
    fn interpolate(&self, y: &[V; 4], t: V) -> V {
        let scale: V = thermite::const_splat!(ratio <V::Element>: 4 / 5);
        // fundsp multiplies by `1 / 1.25` rounded, which is 4/5 rounded.
        spline(y[0], y[1], y[2], y[3], t) * scale
    }
}

/// Easing-curve interpolation between two lattice values, fundsp's `ease_noise`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Eased<Z>(pub Z);

impl<V: FloatVector, Z: Ease<V>> Interpolation<V> for Eased<Z> {
    const SPLINE: bool = false;

    #[inline(always)]
    fn interpolate(&self, y: &[V; 4], t: V) -> V {
        self.0.interpolate(y[1], y[2], t)
    }
}

/// One octave's per-lane constants and cached lattice.
#[derive(Debug, Clone, Copy)]
struct Octave<V: FloatVectorWithBits> {
    frequency: V,
    weight: V,
    /// fundsp's per-octave `rnd.f32()` offset (0 for single-octave noise).
    offset: V,
    /// `rnd2(seed)` for spline noise, else 0.
    shift: V,
    seed_lo: V::Bits,
    seed_hi: V::Bits,
    /// The cell the cached `y` belongs to (NaN before the first tick).
    cell: V,
    y: [V; 4],
}

/// Value noise per lane, fundsp's [`fractal_noise`] (`ValueNoise<V, Spline, OCTAVES>`)
/// or [`fractal_ease_noise`] (`ValueNoise<V, Eased<Z>, OCTAVES>`): the input is each
/// lane's position `x` (cycles of the lowest octave), the output the noise at `x` with
/// the lane's seed. [`single`](Self::single) is fundsp's one-octave `spline_noise` /
/// `ease_noise` instead.
///
/// The arithmetic follows fundsp's order, so `f64` lanes reproduce the scalar functions
/// bit for bit where the vector backend does not fuse multiply-adds, and `f32` lanes
/// within an `f32` ulp or so. The position is not wrapped: in `f32` it loses
/// resolution as it grows, as in fundsp.
#[derive(Debug, Clone, Copy)]
pub struct ValueNoise<V: FloatVectorWithBits, I, const OCTAVES: usize> {
    /// How lattice values are blended: [`Spline`] or [`Eased`].
    pub interpolation: I,
    octaves: [Octave<V>; OCTAVES],
    /// Sum of the octave weights (fundsp divides by it).
    total: V,
}

/// fundsp's `fractal_noise` per lane.
pub type FractalNoise<V, const OCTAVES: usize> = ValueNoise<V, Spline, OCTAVES>;
/// fundsp's `fractal_ease_noise` per lane.
pub type FractalEaseNoise<V, Z, const OCTAVES: usize> = ValueNoise<V, Eased<Z>, OCTAVES>;

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits, I: Interpolation<V>, const OCTAVES: usize> ValueNoise<V, I, OCTAVES>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Element: ToPrimitive,
{
    /// Fractal noise with lane `i` seeded `seeds[i]` (one per lane) and per-lane
    /// `roughness` (weight ratio of successive octaves), as fundsp's fractal functions.
    ///
    /// # Panics
    ///
    /// If `OCTAVES` is 0 or `seeds` is not one per lane.
    #[inline(always)]
    #[may_panic]
    pub fn new(interpolation: I, seeds: &[u64], roughness: V) -> Self {
        assert!(OCTAVES > 0, "at least one octave");
        assert_eq!(seeds.len(), V::LANES, "one seed per lane");
        let mut rngs = [Krull64::from_u64(0); 64];
        assert!(V::LANES <= rngs.len(), "at most 64 lanes");
        for (rng, &s) in rngs.iter_mut().zip(seeds) {
            *rng = Krull64::from_u64(s);
        }
        let mut octaves = [Self::octave(V::ONE, V::ONE); OCTAVES];
        let (mut weight, mut total, mut frequency) = (V::ONE, V::ZERO, V::ONE);
        for oct in &mut octaves {
            *oct = Self::octave(frequency, weight);
            for lane in 0..V::LANES {
                // fundsp draws the offset, then the octave's seed.
                let offset = V::Element::from_f64(rngs[lane].f32() as f64);
                oct.offset = oct.offset.insertv(lane, offset);
                Self::set_seed(oct, lane, rngs[lane].u64());
            }
            total += weight;
            weight *= roughness;
            frequency += frequency;
        }
        Self {
            interpolation,
            octaves,
            total,
        }
    }

    /// One octave seeded `seeds[i]` in lane `i`, no offset: fundsp's `spline_noise(seed,
    /// x)` / `ease_noise(ease, seed, x)`.
    #[inline(always)]
    #[may_panic]
    pub fn single(interpolation: I, seeds: &[u64]) -> Self {
        assert_eq!(OCTAVES, 1, "single-octave noise");
        assert_eq!(seeds.len(), V::LANES, "one seed per lane");
        let mut oct = Self::octave(V::ONE, V::ONE);
        for (lane, &s) in seeds.iter().enumerate() {
            Self::set_seed(&mut oct, lane, s);
        }
        Self {
            interpolation,
            octaves: [oct; OCTAVES],
            total: V::ONE,
        }
    }

    #[inline(always)]
    fn octave(frequency: V, weight: V) -> Octave<V> {
        let zero = V::Bits::splat(crate::math::int(0));
        Octave {
            frequency,
            weight,
            offset: V::ZERO,
            shift: V::ZERO,
            seed_lo: zero,
            seed_hi: zero,
            cell: V::NAN,
            y: [V::ZERO; 4],
        }
    }

    #[inline(always)]
    #[may_panic]
    fn set_seed(oct: &mut Octave<V>, lane: usize, seed: u64) {
        oct.seed_lo = oct.seed_lo.insertv(lane, crate::math::int(seed as u32));
        oct.seed_hi = oct.seed_hi.insertv(lane, crate::math::int((seed >> 32) as u32));
        if I::SPLINE {
            oct.shift = oct.shift.insertv(lane, V::Element::from_f64(rnd2(seed)));
        }
    }

    /// Recomputes the lattice of the lanes whose cell changed.
    #[inline(always)]
    #[may_panic]
    fn refresh(oct: &mut Octave<V>, fx: V) {
        for lane in 0..V::LANES {
            let c = fx.extractv(lane);
            if c == oct.cell.extractv(lane) {
                continue;
            }
            let lo = oct.seed_lo.extractv(lane).to_u64().expect("32-bit seed half");
            let hi = oct.seed_hi.extractv(lane).to_u64().expect("32-bit seed half");
            let seed = lo | (hi << 32);
            let ix = cell(c);
            for j in 0..4 {
                let needed = I::SPLINE || j == 1 || j == 2;
                let y = if needed {
                    point::<V::Element>(seed, ix.wrapping_add(j as i64 - 1))
                } else {
                    V::Element::ZERO
                };
                oct.y[j] = oct.y[j].insertv(lane, y);
            }
            oct.cell = oct.cell.insertv(lane, c);
        }
    }
}

impl<V: FloatVectorWithBits, I: Interpolation<V>, const OCTAVES: usize> Node<V> for ValueNoise<V, I, OCTAVES>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Element: ToPrimitive,
{
    // No recurrence: a function of the input.
    const LATENCY: usize = 1;
    const FMA_OPS: usize = 12 * OCTAVES;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let mut result = V::ZERO;
        for oct in &mut self.octaves {
            // fundsp: octave_x = x frequency + offset, then + rnd2(seed) for splines.
            let p = x * oct.frequency + oct.offset + oct.shift;
            let fx = p.floor();
            if fx.cmp_ne(oct.cell).any() {
                Self::refresh(oct, fx);
            }
            result += oct.weight * self.interpolation.interpolate(&oct.y, p - fx);
        }
        result / self.total
    }

    /// Drops the cached lattice cells (the output depends only on the input).
    #[inline(always)]
    fn reset(&mut self) {
        for oct in &mut self.octaves {
            oct.cell = V::NAN;
            oct.y = [V::ZERO; 4];
        }
    }
}
