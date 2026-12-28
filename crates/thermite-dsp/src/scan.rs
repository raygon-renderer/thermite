//! First-order linear recurrences with time in lanes: `$x_t = a_t x_{t-1} + b_t$` over the
//! `LANES` consecutive samples of a vector, in `$\log_2$ LANES` steps.
//!
//! One stream's recurrence cannot run a lane per voice, but it is an associative scan: the
//! pairs `$(a, b)$` compose as `$(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$`, so a
//! Hillis-Steele ladder (shift by 1, 2, 4, ... lanes and combine) gives every prefix at
//! once. A block's last lane carries into the next. This covers running sums, leaky
//! integrators and fixed one-pole smoothers on a single stream, and, on wrapping integer
//! lanes, the integrators of a CIC filter bit for bit.
//!
//! Each stage is a cross-register [`align`](GenericVector::align). Where the backend has no
//! native align ([`HAS_NATIVE_ALIGN`](GenericVector::HAS_NATIVE_ALIGN) is false) the ladder
//! would be a chain of emulated shuffles, so the lanes are walked in order instead.

use thermite::generic_array::GenericArray;
use thermite::prelude::*;

/// Lane `t` of `v` moved to lane `t + s`, and the low `s` lanes take `fill`. `$off = L - s$`.
macro_rules! shifted {
    ($fill:expr, $v:expr, $off:literal) => {
        W::splat($fill).align::<$off>($v)
    };
}

/// Runs `$stage!(offset)` for the ladder offsets of `W::LANES` (shift 1, 2, 4, ...), or
/// `$fallback` when the backend has no native align or the width is not covered.
macro_rules! ladder {
    ($stage:ident, $fallback:block) => {
        if const { !W::HAS_NATIVE_ALIGN } $fallback
        else if const { W::LANES == 1 } {}
        else if const { W::LANES == 2 } { $stage!(1); }
        else if const { W::LANES == 4 } { $stage!(3); $stage!(2); }
        else if const { W::LANES == 8 } { $stage!(7); $stage!(6); $stage!(4); }
        else if const { W::LANES == 16 } { $stage!(15); $stage!(14); $stage!(12); $stage!(8); }
        else if const { W::LANES == 32 } {
            $stage!(31); $stage!(30); $stage!(28); $stage!(24); $stage!(16);
        }
        else if const { W::LANES == 64 } {
            $stage!(63); $stage!(62); $stage!(60); $stage!(56); $stage!(48); $stage!(32);
        }
        else $fallback
    };
}

/// The inclusive scan of the pairs `$(a_t, b_t)$` in the lanes: lane `t` of the result is
/// `$(A_t, B_t)$` with `$A_t = a_t \cdots a_0$` and `$B_t$` the recurrence's value at `t`
/// from a zero start. With a carried-in state `c`, `$x_t = B_t + A_t c$`.
///
/// For a time-varying coefficient (a ramped smoother, per-sample decay). The products
/// `$A_t$` round once per stage. For a fixed coefficient near 1 use [`AffineScan`], which
/// keeps `$a - 1$` exact.
#[inline(always)]
#[thermite::no_panic]
pub fn scan_affine<W: FloatVector>(a: W, b: W) -> (W, W) {
    let (mut a, mut b) = (a, b);
    macro_rules! stage {
        ($off:literal) => {{
            let sb = shifted!(W::Element::ZERO, b, $off);
            let sa = shifted!(W::Element::ONE, a, $off);
            b = a.mul_adde(sb, b);
            a *= sa;
        }};
    }
    ladder!(stage, {
        let mut av: GenericArray<W::Element, W::Lanes> = GenericArray::default();
        let mut bv: GenericArray<W::Element, W::Lanes> = GenericArray::default();
        a.copy_to_slice(&mut av);
        b.copy_to_slice(&mut bv);
        for t in 1..W::LANES {
            bv[t] = av[t].mul_add(bv[t - 1], bv[t]);
            av[t] = av[t] * av[t - 1];
        }
        a = W::from_slice(&av);
        b = W::from_slice(&bv);
    });
    (a, b)
}

/// The inclusive prefix sum of `v` plus a carried-in `carry` in every lane, on any numeric
/// lanes. On integer lanes the adds wrap, which is what a CIC integrator needs: wrapped
/// two's-complement partial sums still give the exact output once the combs subtract.
#[inline(always)]
#[thermite::no_panic]
pub fn prefix_sum_carry<W: NumericVector>(v: W, carry: W::Element) -> W {
    v.prefix_sum() + W::splat(carry)
}

/// The recurrence `$x_t = a x_{t-1} + b_t$` with a fixed coefficient, time in lanes.
///
/// Built from `$d = a - 1$` (the delta form): every power `$a^n$` the ladder and the carry
/// need is kept as `$a^n - 1$`, from `$(1 + d)^{2n} - 1 = d_n (2 + d_n)$` and `$d_{n+1} = d_n +
/// d + d_n d$`, and applied as `$v + (a^n - 1) v$`. A leaky integrator `$x_t = x_{t-1} + c
/// (u_t - x_{t-1})$` has `$d = -c$`. With `c` small, `$a = 1 - c$` itself would round away most
/// of `c` (in f32 a time constant of `$10^4$` samples would be off by about 0.1%).
///
/// One block costs `$\log_2$ LANES` shift-and-FMA stages plus the carry, against `LANES`
/// dependent steps sample by sample. Only the carry passes from block to block.
#[derive(Debug, Clone)]
pub struct AffineScan<W: FloatVector> {
    /// `$a^{2^i} - 1$` for ladder stage `i`, splatted.
    stage: [W; 6],
    /// Lane `t` is `$a^{t + 1} - 1$`: how the carried-in state reaches lane `t`.
    carry: W,
    /// `$a^L - 1$` (the carry's last lane), splatted.
    last: W,
}

#[thermite::no_panic_all]
impl<W: FloatVector> AffineScan<W> {
    /// The recurrence with coefficient `$a = 1 + d$`, given `d` (`a_minus_one`).
    // RULE ZERO: construction only (six splats and a scalar power table).
    pub fn new(a_minus_one: W::Element) -> Self {
        let d = a_minus_one;
        let two = W::Element::ONE + W::Element::ONE;
        let mut stage = [W::ZERO; 6];
        let mut ds = d;
        for s in stage.iter_mut() {
            *s = W::splat(ds);
            ds = ds * (two + ds);
        }
        let mut lanes: GenericArray<W::Element, W::Lanes> = GenericArray::default();
        let mut dn = d;
        for l in lanes.iter_mut() {
            *l = dn;
            dn = dn.mul_add(d, dn + d);
        }
        Self {
            stage,
            carry: W::from_slice(&lanes),
            last: W::splat(lanes[W::LANES - 1]),
        }
    }

    /// The recurrence with coefficient `a` (exact when `a - 1` is). Use [`new`](Self::new)
    /// with `a - 1` computed directly when `a` is close to 1.
    // RULE ZERO: construction only. Forwards to `new`.
    pub fn from_coefficient(a: W::Element) -> Self {
        Self::new(a - W::Element::ONE)
    }

    /// One block: lane `t` of the result is `$x_t$` for inputs `$b_t$` (lanes in time order)
    /// and the state `carry` before the block. The next block's carry is the last lane.
    #[inline(always)]
    pub fn scan(&self, b: W, carry: W::Element) -> W {
        let c = W::splat(carry);
        self.ladder(b) + self.carry.mul_adde(c, c)
    }

    /// The block's values from a zero state: the ladder alone.
    #[inline(always)]
    fn ladder(&self, b: W) -> W {
        let mut b = b;
        let mut i = 0;
        macro_rules! stage {
            ($off:literal) => {{
                let sb = shifted!(W::Element::ZERO, b, $off);
                b += self.stage[i].mul_adde(sb, sb);
                i += 1;
            }};
        }
        ladder!(stage, {
            let mut bv: GenericArray<W::Element, W::Lanes> = GenericArray::default();
            b.copy_to_slice(&mut bv);
            let d = self.stage[0].extractv(0);
            for t in 1..W::LANES {
                bv[t] = bv[t] + d.mul_add(bv[t - 1], bv[t - 1]);
            }
            b = W::from_slice(&bv);
        });
        let _ = i;
        b
    }

    /// Runs the recurrence in place over `buf` (inputs in, states out), whole vectors, from
    /// the state `*carry`, which is left at the last state.
    ///
    /// # Panics
    ///
    /// If `buf.len()` is not a multiple of `W::LANES`.
    #[inline(always)]
    #[may_panic]
    pub fn process(&self, buf: &mut [W::Element], carry: &mut W::Element) {
        run::<W>(self, buf, carry);
    }
}

/// The carry stays splatted from block to block and steps as `$c' = y_{L-1} + ((a^L - 1) c +
/// c)$`, where `$y_{L-1}$` is the ladder's last lane (off the carry chain): the same
/// operations, in the same order, as the stored last lane, so the two agree bit for bit,
/// and the loop-carried chain is one FMA and one add instead of passing through a lane
/// extract and broadcast.
#[thermite::dispatch(W, outline)]
fn run<W: FloatVector>(s: &AffineScan<W>, buf: &mut [W::Element], carry: &mut W::Element) {
    let l = W::LANES;
    assert!(buf.len().is_multiple_of(l), "length is not whole vectors");
    let mut c = W::splat(*carry);
    let mut n = 0;
    while n < buf.len() {
        // SAFETY: `n + l <= buf.len()`.
        let y = s.ladder(unsafe { W::load(buf.as_ptr().add(n)) });
        let x = y + s.carry.mul_adde(c, c);
        unsafe { x.store(buf.as_mut_ptr().add(n)) };
        c = W::splat(y.extractv(l - 1)) + s.last.mul_adde(c, c);
        n += l;
    }
    *carry = c.extractv(0);
}
