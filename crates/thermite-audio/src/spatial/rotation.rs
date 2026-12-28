//! Rotating an ambisonic sound field: the basis of head tracking.
//!
//! A rotation `R` of the field maps a source encoded from direction `d` to the encoding
//! from `R d`: `Y(R d) = M Y(d)` for one `N x N` matrix `M`. Rotations never mix degrees,
//! so `M` is block diagonal with one `(2l + 1)`-square block per degree, and SN3D only
//! scales whole degrees, so the blocks are the same as for orthonormal harmonics.
//!
//! For head tracking the bus is encoded in world coordinates and rotated into the
//! listener's head frame before the binaural decoder: with the head's orientation `H`
//! (its columns the head's front, left and up axes in world coordinates), the rotation
//! is `H^T` ([`head_rotation`]). The decoder's filters never change.
//!
//! - [`sh_rotation`]: the matrix, by the Ivanic-Ruedenberg recurrence.
//! - [`Rotator`]: rotates bus blocks, ramping the matrix across each block so a moving
//!   head does not click.

use thermite::element::FloatElement;
use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::ambisonics::mix;

/// ACN channel of degree `l`, order `a`.
#[inline(always)]
#[thermite::no_panic]
fn ch(l: isize, a: isize) -> usize {
    (l * (l + 1) + a) as usize
}

/// The recurrence's `P(i, a, b)` at degree `l`, from degree 1 and degree `l - 1` of `m`.
#[inline(always)]
#[thermite::no_panic]
fn p<E: FloatElement, const N: usize>(m: &[[E; N]; N], l: isize, i: isize, a: isize, b: isize) -> E {
    // Every channel here is below `N = (L + 1)^2` (checked in `ShRotation::new`).
    let at = |r: usize, c: usize| m.get(r).and_then(|row| row.get(c)).copied().unwrap_or(E::ZERO);
    let (row, prev) = (ch(1, i), ch(l - 1, a));
    if b == l {
        at(row, ch(1, 1)) * at(prev, ch(l - 1, l - 1)) - at(row, ch(1, -1)) * at(prev, ch(l - 1, -l + 1))
    } else if b == -l {
        at(row, ch(1, 1)) * at(prev, ch(l - 1, -l + 1)) + at(row, ch(1, -1)) * at(prev, ch(l - 1, l - 1))
    } else {
        at(row, ch(1, 0)) * at(prev, ch(l - 1, b))
    }
}

/// One term `c P(i, a, b)` of an entry's recurrence (`c = 0`: unused).
#[derive(Debug, Clone, Copy)]
struct Term<E> {
    c: E,
    i: i8,
    a: i8,
}

/// Rotation matrices for an order-`L` (`N = (L + 1)^2` channel, ACN) bus, SN3D or N3D
/// alike: for a 3D rotation `r` (row-major, acting on column vectors in the x front, y
/// left, z up frame), [`matrix`](Self::matrix) returns `M` with row `i` holding output
/// channel `i`'s weights, so `Y(r d) = M Y(d)`.
///
/// Degree 1 is `r` itself in the channel order `(y, z, x)`. Each higher degree follows
/// from the one below by the recurrence of J. Ivanic and K. Ruedenberg, "Rotation
/// matrices for real spherical harmonics. Direct determination by recursion", J. Phys.
/// Chem. 100 (1996) and its 1998 erratum. The recurrence's coefficients depend only on
/// the indices, so they are computed once here. Each matrix then costs a few products
/// per entry, cheap enough per audio block.
#[derive(Debug, Clone)]
pub struct ShRotation<E, const L: usize, const N: usize> {
    terms: [[[Term<E>; 5]; N]; N],
}

#[thermite::no_panic_all]
impl<E: FloatElement, const L: usize, const N: usize> Default for ShRotation<E, L, N> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, const L: usize, const N: usize> ShRotation<E, L, N> {
    /// Precomputes the recurrence coefficients for order `L`. `N` must be `(L + 1)^2`
    /// (checked at compile time).
    pub fn new() -> Self {
        const { assert!(N == (L + 1) * (L + 1), "N must be (L + 1)^2") };
        let zero = Term { c: E::ZERO, i: 0, a: 0 };
        let mut terms = [[[zero; 5]; N]; N];
        let half = const { E::ConstRatio::<1, 2>::VALUE };
        let sqrt2 = <E as FloatElement>::sqrt(const { E::ConstInt::<2>::VALUE });
        for l in 2..=L as isize {
            for a in -l..=l {
                for b in -l..=l {
                    let denom = if b.abs() == l {
                        2 * l * (2 * l - 1)
                    } else {
                        (l + b) * (l - b)
                    };
                    let ratio = |num: isize| {
                        <E as FloatElement>::sqrt(
                            E::from_int(num as thermite::LargeInt) / E::from_int(denom as thermite::LargeInt),
                        )
                    };
                    let u = ratio((l + a) * (l - a));
                    let v = ratio(if a == 0 { 2 } else { 1 } * (l + a.abs() - 1) * (l + a.abs())) * half;
                    let w = ratio((l - a.abs() - 1) * (l - a.abs())) * half;
                    let t = |c: E, i: isize, a: isize| Term {
                        c,
                        i: i as i8,
                        a: a as i8,
                    };
                    // u U + v V + w W, written out per case. Zero coefficients mark
                    // terms whose indices fall outside degree l - 1.
                    let list = if a == 0 {
                        [t(u, 0, 0), t(-v, 1, 1), t(-v, -1, -1), zero, zero]
                    } else if a > 0 {
                        let s = if a == 1 { sqrt2 } else { E::ONE };
                        let v2 = if a == 1 { E::ZERO } else { -v };
                        [
                            t(u, 0, a),
                            t(v * s, 1, a - 1),
                            t(v2, -1, -a + 1),
                            t(-w, 1, a + 1),
                            t(-w, -1, -a - 1),
                        ]
                    } else {
                        let s = if a == -1 { sqrt2 } else { E::ONE };
                        let v2 = if a == -1 { E::ZERO } else { v };
                        [
                            t(u, 0, a),
                            t(v * s, -1, -a - 1),
                            t(v2, 1, a + 1),
                            t(-w, 1, a - 1),
                            t(w, -1, -a + 1),
                        ]
                    };
                    terms[ch(l, a)][ch(l, b)] = list;
                }
            }
        }
        Self { terms }
    }

    /// The matrix for rotation `r` (a proper rotation: orthogonal, determinant 1).
    pub fn matrix(&self, r: [[E; 3]; 3]) -> [[E; N]; N] {
        let mut m = [[E::ZERO; N]; N];
        m[0][0] = E::ONE;
        if L == 0 {
            return m;
        }
        // Degree 1: channels 1, 2, 3 are y, z, x.
        let axis = [1usize, 2, 0];
        for i in 0..3 {
            for j in 0..3 {
                m[1 + i][1 + j] = r[axis[i]][axis[j]];
            }
        }
        for l in 2..=L as isize {
            for a in -l..=l {
                for b in -l..=l {
                    let (ra, cb) = (ch(l, a), ch(l, b));
                    let mut value = E::ZERO;
                    if let Some(terms) = self.terms.get(ra).and_then(|r| r.get(cb)) {
                        for term in terms {
                            if term.c != E::ZERO {
                                value = term.c.mul_adde(p(&m, l, term.i as isize, term.a as isize, b), value);
                            }
                        }
                    }
                    if let Some(v) = m.get_mut(ra).and_then(|r| r.get_mut(cb)) {
                        *v = value;
                    }
                }
            }
        }
        m
    }
}

/// [`ShRotation::matrix`] without keeping the coefficient table.
#[thermite::no_panic]
pub fn sh_rotation<E: FloatElement, const L: usize, const N: usize>(r: [[E; 3]; 3]) -> [[E; N]; N] {
    ShRotation::<E, L, N>::new().matrix(r)
}

/// The field rotation for head tracking: maps world directions into the head frame of
/// a listener turned `yaw` radians to the left (about up), then pitched `pitch` up (nose
/// toward up), then rolled `roll` (toward the left ear going up, i.e. right ear down).
/// The head's orientation is `H = Rz(yaw) Ry(-pitch) Rx(roll)`. The result is `H^T`, ready
/// for [`sh_rotation`].
#[thermite::no_panic]
pub fn head_rotation<E: FloatElement + ScalarMath>(yaw: E, pitch: E, roll: E) -> [[E; 3]; 3] {
    let (sy, cy) = yaw.scalar_sin_cos();
    let (sp, cp) = pitch.scalar_sin_cos();
    let (sr, cr) = roll.scalar_sin_cos();
    let z = E::ZERO;
    let rz = [[cy, -sy, z], [sy, cy, z], [z, z, E::ONE]];
    // Ry(-pitch): front tips toward up.
    let ry = [[cp, z, -sp], [z, E::ONE, z], [sp, z, cp]];
    let rx = [[E::ONE, z, z], [z, cr, -sr], [z, sr, cr]];
    transpose(&mul3(&mul3(&rz, &ry), &rx))
}

/// `a b` for 3 x 3 matrices.
#[inline(always)]
#[thermite::no_panic]
fn mul3<E: FloatElement>(a: &[[E; 3]; 3], b: &[[E; 3]; 3]) -> [[E; 3]; 3] {
    let mut c = [[E::ZERO; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

/// Frames per matrix step while ramping.
const STEP: usize = 16;

/// Rotates bus frames `[T][N]` by an [`sh_rotation`] matrix, moving linearly from the
/// previous matrix to the newly [`set`](Self::set) one over the next
/// [`process`](Self::process) call, in steps of 16 frames. Between steps the matrix is a
/// blend of two rotations, which for the small per-block changes of head motion stays
/// within a fraction of a percent of a rotation.
///
/// Cost: `N` FMAs (one `F` frame wide) per output frame, the same kernel as
/// [`decode_block`](super::ambisonics::decode_block), plus `N` frame-wide FMAs per 16-frame ramp step. The matrix is
/// block diagonal (84 of 256 entries nonzero at order 3), but one dense frame-wide
/// FMA per channel beats gathering the blocks apart.
#[derive(Debug, Clone)]
pub struct Rotator<F: FloatVector, const N: usize> {
    /// Columns (`[c][r]`, as [`Decoder::from_columns`](super::ambisonics::Decoder::from_columns) takes them).
    current: [[F::Element; N]; N],
    target: [[F::Element; N]; N],
}

#[thermite::no_panic_all]
impl<F: FloatVector, const N: usize> Default for Rotator<F, N>
where
    F::Element: FloatElement,
{
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

#[thermite::no_panic_all]
impl<F: FloatVector, const N: usize> Rotator<F, N>
where
    F::Element: FloatElement,
{
    /// The identity rotation.
    #[inline(always)]
    pub fn new() -> Self {
        let mut id = [[F::Element::ZERO; N]; N];
        for (i, row) in id.iter_mut().enumerate() {
            row[i] = F::Element::ONE;
        }
        Self {
            current: id,
            target: id,
        }
    }

    /// The matrix (row `i` = output channel `i`, as [`sh_rotation`] returns) to reach by
    /// the end of the next [`process`](Self::process).
    #[inline(always)]
    pub fn set(&mut self, matrix: [[F::Element; N]; N]) {
        self.target = transpose(&matrix);
    }

    /// Jumps to the target matrix without a ramp.
    #[inline(always)]
    pub fn snap(&mut self) {
        self.current = self.target;
    }

    /// Writes the rotated `input` to `output` (both `[T][N]`).
    ///
    /// # Panics
    ///
    /// If the lengths differ or are not whole frames.
    #[inline(always)]
    #[may_panic]
    pub fn process(&mut self, input: &[F::Element], output: &mut [F::Element]) {
        rotate::<F, N>(self, input, output);
    }
}

#[thermite::dispatch(F)]
fn rotate<F: FloatVector, const N: usize>(rot: &mut Rotator<F, N>, input: &[F::Element], output: &mut [F::Element]) {
    assert_eq!(input.len(), output.len(), "input and output lengths differ");
    // An empty block leaves the ramp to the next one.
    if input.is_empty() {
        return;
    }
    let frames = input.len() / N;
    output.fill(F::Element::ZERO);
    if rot.current == rot.target || frames == 0 {
        mix::<F>(rot.target.as_flattened(), input, output);
        rot.current = rot.target;
        return;
    }
    let steps = frames.div_ceil(STEP);
    let total = F::Element::from_int(steps as thermite::LargeInt);
    let mut cols = [[F::Element::ZERO; N]; N];
    for (s, (x, y)) in input.chunks(STEP * N).zip(output.chunks_mut(STEP * N)).enumerate() {
        let t = F::splat(F::Element::from_int((s + 1) as thermite::LargeInt) / total);
        // Each column is one frame: `C + t (T - C)`.
        let mut c = 0;
        while c < N {
            let a = F::from_slice(&rot.current[c]);
            let b = F::from_slice(&rot.target[c]);
            (b - a).mul_adde(t, a).copy_to_slice(&mut cols[c]);
            c += 1;
        }
        mix::<F>(cols.as_flattened(), x, y);
    }
    rot.current = rot.target;
}

/// `M^T`: [`Decoder::from_columns`](super::ambisonics::Decoder::from_columns) takes columns.
#[inline(always)]
#[thermite::no_panic]
fn transpose<E: Copy, const N: usize>(m: &[[E; N]; N]) -> [[E; N]; N] {
    let mut t = *m;
    for i in 0..N {
        for j in 0..N {
            t[j][i] = m[i][j];
        }
    }
    t
}
