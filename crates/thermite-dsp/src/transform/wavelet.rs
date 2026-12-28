//! Discrete wavelet transforms by lifting: decimated (Mallat) and stationary, float lanes
//! and the integer 5/3. The reference documentation is on [`Dwt`].

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use thermite::const_element;
use thermite::prelude::*;

/// The built-in wavelets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wavelet {
    /// The Haar wavelet (PyWavelets `haar`, `db1`).
    Haar,
    /// The LeGall 5/3 biorthogonal wavelet (PyWavelets `bior2.2`, JPEG 2000 reversible).
    LeGall53,
    /// The Cohen-Daubechies-Feauveau 9/7 biorthogonal wavelet (PyWavelets `bior4.4`, JPEG
    /// 2000 irreversible).
    Cdf97,
    /// Daubechies' orthonormal wavelet with two vanishing moments, D4 (PyWavelets `db2`).
    Db2,
}

impl Wavelet {
    /// The number of vanishing moments of the analysis highpass: details of a polynomial
    /// of lower degree are zero away from the borders.
    pub const fn vanishing_moments(self) -> usize {
        match self {
            Wavelet::Haar => 1,
            Wavelet::LeGall53 | Wavelet::Db2 => 2,
            Wavelet::Cdf97 => 4,
        }
    }

    /// Whether the transform is orthogonal under [`Normalization::Sqrt2`] with
    /// [`Border::Periodic`] (it then preserves energy).
    pub const fn is_orthogonal(self) -> bool {
        matches!(self, Wavelet::Haar | Wavelet::Db2)
    }
}

/// How lifting steps read past the ends of a band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Border {
    /// Whole-sample symmetric extension, `$x_{-k} = x_k$`, `$x_{n-1+k} = x_{n-1-k}$`.
    Symmetric,
    /// Circular: `$x_{k+n} = x_k$`. The length must be even at every level.
    Periodic,
}

/// The gains of the two bands. See [`Dwt`'s normalization notes](Dwt#normalization).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Normalization {
    /// Lowpass DC gain and highpass Nyquist gain `$\sqrt2$` (orthonormal for Haar and db2,
    /// PyWavelets' convention).
    #[default]
    Sqrt2,
    /// Lowpass DC gain 1, highpass Nyquist gain 2 (JPEG 2000).
    UnitDc,
}

/// Which band a lifting step changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKind {
    /// Adds a filter of the even band `s` to the odd band `d`.
    Predict,
    /// Adds a filter of the odd band `d` to the even band `s`.
    Update,
}

/// One lifting step: `$t_i \mathrel{+}= c_0 u_{i+o} + c_1 u_{i+o+1}$`, with `t` the band
/// the step changes and `u` the other one. A zero `$c_1$` makes it a one-tap step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiftingStep<E> {
    /// Predict (`t = d`, `u = s`) or update (`t = s`, `u = d`).
    pub kind: StepKind,
    /// The offset `o` of the first tap.
    pub offset: isize,
    /// The coefficients of `$u_{i+o}$` and `$u_{i+o+1}$`.
    pub coefs: [E; 2],
}

impl<E: FloatElement> LiftingStep<E> {
    const fn new(kind: StepKind, offset: isize, coefs: [E; 2]) -> Self {
        Self { kind, offset, coefs }
    }
}

/// A discrete wavelet transform by lifting (W. Sweldens, "The lifting scheme: a
/// custom-design construction of biorthogonal wavelets", Applied and Computational Harmonic
/// Analysis 3(2), 1996; I. Daubechies and W. Sweldens, "Factoring wavelet transforms into
/// lifting steps", J. Fourier Analysis and Applications 4(3), 1998): the steps, the band
/// scales and the border rule.
///
/// A level splits the signal `x` into its even samples `$s_i = x_{2i}$` and odd samples
/// `$d_i = x_{2i+1}$`, then alternates _predict_ steps, which add a two-tap filter of `s`
/// to `d`, and _update_ steps, which add a two-tap filter of `d` to `s`:
///
/// ```math
/// d_i \mathrel{+}= c_0 s_{i+o} + c_1 s_{i+o+1}, \qquad
/// s_i \mathrel{+}= c_0 d_{i+o} + c_1 d_{i+o+1},
/// ```
///
/// and finally scales `s` by `$k_s$` and `d` by `$k_d$`. `s` is the approximation (lowpass)
/// band and `d` the detail (highpass) band. The inverse runs the steps backwards with the
/// signs flipped, so it undoes the forward transform whatever the steps read at the
/// borders: reconstruction is exact up to rounding for every border rule and every length.
///
/// | [`Wavelet`] | steps (`o`: `$c_0, c_1$`) | vanishing moments |
/// |---|---|---|
/// | `Haar` | P 0: `$-1$`; U 0: `$\frac12$` | 1 |
/// | `LeGall53` | P 0: `$-\frac12, -\frac12$`; U -1: `$\frac14, \frac14$` | 2 |
/// | `Cdf97` | P 0: `$\alpha, \alpha$`; U -1: `$\beta, \beta$`; P 0: `$\gamma, \gamma$`; U -1: `$\delta, \delta$` | 4 |
/// | `Db2` | P 1: `$-1/\sqrt3$`; U -1: `$\frac{\sqrt3}{4}, \frac{6 - 3\sqrt3}{4}$`; P 0: `$-\frac13$` | 2 |
///
/// The CDF 9/7 constants (A. Cohen, I. Daubechies and J.-C. Feauveau, "Biorthogonal bases
/// of compactly supported wavelets", Comm. Pure Appl. Math. 45(5), 1992) come from
/// Daubechies and Sweldens' factoring (section 7.7) of the 9-tap analysis lowpass, computed
/// to full precision: `$\alpha \approx -1.586134342$`, `$\beta \approx -0.05298011854$`,
/// `$\gamma \approx 0.8829110762$`, `$\delta \approx 0.4435068522$`. The db2 (D4) steps
/// factor I. Daubechies' four-tap orthonormal filter ("Orthonormal bases of compactly
/// supported wavelets", Comm. Pure Appl. Math. 41(7), 1988) in the phase PyWavelets uses.
/// LeGall 5/3 is D. Le Gall and A. Tabatabai, "Sub-band coding of digital images using
/// symmetric short kernel filters and arithmetic coding techniques", ICASSP 1988. It and
/// the 9/7 are the reversible and irreversible wavelets of JPEG 2000 (ISO/IEC 15444-1,
/// Annex F).
///
/// # Normalization
///
/// [`Normalization::Sqrt2`] gives the approximation filter a DC gain of `$\sqrt2$` and the
/// detail filter a Nyquist gain of `$\sqrt2$`: orthonormal for Haar and db2, and the
/// convention of PyWavelets' `bior2.2` (5/3) and `bior4.4` (9/7). For the 9/7 this is
/// Daubechies and Sweldens' `$\zeta = \sqrt2 / K \approx 1.1496$` scaling. The unscaled
/// 9/7 steps have the lowpass DC gain `$K \approx 1.2302$`. [`Normalization::UnitDc`]
/// divides it out (`$k_s = 1/K$`, `$k_d = K$`) as JPEG 2000 does, for a lowpass DC gain of 1
/// and a highpass Nyquist gain of 2, and the same gains for the other wavelets.
///
/// Signs: the detail band is "odd sample minus its prediction", so a Nyquist-rate input
/// with `$x_{2i} = 1$` gives negative details. PyWavelets' `db2` detail is the same, and
/// its `haar`, `bior2.2` and `bior4.4` details are the negative of these. With
/// [`Border::Periodic`] the bands equal PyWavelets' `mode="periodization"` coefficients
/// index for index (up to that sign).
///
/// # Borders
///
/// A step that reads past either end of `s` or `d` maps the index through the signal:
/// [`Border::Symmetric`] reflects the sample position about the first and last samples
/// (whole-sample symmetric extension, `$x_{-k} = x_k$`, PyWavelets' `reflect` mode and
/// JPEG 2000's extension), [`Border::Periodic`] wraps it (the length must then be even at
/// every level). For the symmetric wavelets (5/3, 9/7, and Haar on even lengths) the
/// symmetric rule is exactly the transform of the symmetrically extended signal. For db2 it
/// is a mirror of the intermediate sequences, still perfectly invertible but not a signal
/// extension.
///
/// # Layout
///
/// Lanes are channels: `x` holds one vector per sample and every lane is transformed on
/// its own. A level leaves `s` in `x[..ceil(n/2)]` and `d` after it. [`forward`](Self::forward)
/// with several levels repeats on the approximation, leaving the Mallat layout
/// `[a_L | d_L | d_{L-1} | ... | d_1]` ([`approx_len`], [`detail_range`]).
///
/// The stationary (undecimated, "a trous") transform, [`swt_forward`](Self::swt_forward),
/// runs the same steps at every sample with the taps dilated by `$2^{j-1}$` at level `j`
/// (M. J. Shensa, "The discrete wavelet transform: wedding the a trous and Mallat
/// algorithms", IEEE Trans. Signal Processing 40(10), 1992; G. P. Nason and B. W. Silverman,
/// "The stationary wavelet transform and some statistical applications", Lecture Notes in
/// Statistics 103, 1995). [`modwt_forward`](Self::modwt_forward) is the same transform
/// scaled as Percival and Walden's maximal overlap DWT, with its multiresolution analysis.
///
/// [`legall53_forward_int`] is the integer-to-integer 5/3 of JPEG 2000 on integer lanes (A.
/// R. Calderbank, I. Daubechies, W. Sweldens and B.-L. Yeo, "Wavelet transforms that map
/// integers to integers", Applied and Computational Harmonic Analysis 5(3), 1998).
#[derive(Debug, Clone, PartialEq)]
pub struct Dwt<E> {
    steps: Vec<LiftingStep<E>>,
    /// `k_s`, `k_d` and their reciprocals.
    ks: E,
    kd: E,
    inv_ks: E,
    inv_kd: E,
    border: Border,
}

impl<E: FloatElement> Dwt<E> {
    /// One of the built-in wavelets.
    pub fn new(wavelet: Wavelet, border: Border, norm: Normalization) -> Self {
        use StepKind::{Predict, Update};
        let one = E::ONE;
        let half = const_element!(ratio <E>: 1 / 2);
        let quarter = const_element!(ratio <E>: 1 / 4);
        let sqrt2 = sqrt2::<E>();
        let frac_1_sqrt2 = frac_1_sqrt2::<E>();
        let unit = norm == Normalization::UnitDc;
        let (steps, scales) = match wavelet {
            Wavelet::Haar | Wavelet::LeGall53 => {
                let steps = if wavelet == Wavelet::Haar {
                    vec![LiftingStep::new(Predict, 0, [-one, E::ZERO]), LiftingStep::new(Update, 0, [half, E::ZERO])]
                } else {
                    vec![LiftingStep::new(Predict, 0, [-half, -half]), LiftingStep::new(Update, -1, [quarter, quarter])]
                };
                // Unscaled: lowpass DC gain 1, highpass Nyquist gain 2.
                let scales = if unit { (one, one, one, one) } else { (sqrt2, frac_1_sqrt2, frac_1_sqrt2, sqrt2) };
                (steps, scales)
            }
            Wavelet::Cdf97 => {
                let alpha = const_element!(ratio <E>: -7143314031860619 / 4503599627370496);
                let beta = const_element!(ratio <E>: -7635239752423479 / 144115188075855872);
                let gamma = const_element!(ratio <E>: 7952555981524790 / 9007199254740992);
                let delta = const_element!(ratio <E>: 7989509174405961 / 18014398509481984);
                // K (unscaled lowpass DC gain) and zeta = sqrt(2) / K.
                let k = const_element!(ratio <E>: 5540211640491527 / 4503599627370496);
                let inv_k = const_element!(ratio <E>: 7321889819303804 / 9007199254740992);
                let zeta = const_element!(ratio <E>: 5177357942330465 / 4503599627370496);
                let inv_zeta = const_element!(ratio <E>: 7835042440400412 / 9007199254740992);
                let steps = vec![
                    LiftingStep::new(Predict, 0, [alpha, alpha]),
                    LiftingStep::new(Update, -1, [beta, beta]),
                    LiftingStep::new(Predict, 0, [gamma, gamma]),
                    LiftingStep::new(Update, -1, [delta, delta]),
                ];
                let scales = if unit { (inv_k, k, k, inv_k) } else { (zeta, inv_zeta, inv_zeta, zeta) };
                (steps, scales)
            }
            Wavelet::Db2 => {
                // -1/sqrt(3), sqrt(3)/4, (6 - 3 sqrt(3))/4.
                let p1 = const_element!(ratio <E>: -5200308914369308 / 9007199254740992);
                let u0 = const_element!(ratio <E>: 7800463371553962 / 18014398509481984);
                let u1 = const_element!(ratio <E>: 7240415299122177 / 36028797018963968);
                let steps = vec![
                    LiftingStep::new(Predict, 1, [p1, E::ZERO]),
                    LiftingStep::new(Update, -1, [u0, u1]),
                    LiftingStep::new(Predict, 0, [const_element!(ratio <E>: -1 / 3), E::ZERO]),
                ];
                // (sqrt(3) + 1) / sqrt(6) and its reciprocal.
                // UnitDc: those times 1/sqrt(2), sqrt(2).
                let ks = const_element!(ratio <E>: 5023112685070582 / 4503599627370496);
                let kd = const_element!(ratio <E>: 8075633924731145 / 9007199254740992);
                let ks_unit = const_element!(ratio <E>: 7103754084555150 / 9007199254740992);
                let kd_unit = const_element!(ratio <E>: 5710335510557526 / 4503599627370496);
                let scales = if unit { (ks_unit, kd_unit, kd_unit, ks_unit) } else { (ks, kd, kd, ks) };
                (steps, scales)
            }
        };
        let (ks, kd, inv_ks, inv_kd) = scales;
        Self { steps, ks, kd, inv_ks, inv_kd, border }
    }

    /// A transform from custom lifting steps (applied in order) and band scales.
    ///
    /// # Panics
    ///
    /// If `ks` or `kd` is zero.
    pub fn custom(steps: &[LiftingStep<E>], ks: E, kd: E, border: Border) -> Self {
        assert!(ks != E::ZERO && kd != E::ZERO, "band scales must be nonzero");
        Self { steps: steps.to_vec(), ks, kd, inv_ks: E::ONE / ks, inv_kd: E::ONE / kd, border }
    }

    /// The lifting steps, in forward order.
    #[thermite::no_panic]
    pub fn steps(&self) -> &[LiftingStep<E>] {
        &self.steps
    }

    /// The scales `$(k_s, k_d)$` of the approximation and detail bands.
    #[thermite::no_panic]
    pub fn scales(&self) -> (E, E) {
        (self.ks, self.kd)
    }

    /// The border rule.
    #[thermite::no_panic]
    pub fn border(&self) -> Border {
        self.border
    }

    /// The same steps and scales with another border rule.
    pub fn with_border(&self, border: Border) -> Self {
        Self { border, ..self.clone() }
    }

    /// `levels` levels of the forward transform of `x` in place, into the Mallat layout
    /// `[a_L | d_L | ... | d_1]`. Allocates a scratch buffer of `x.len() / 2` vectors.
    ///
    /// # Panics
    ///
    /// As [`forward_with_scratch`](Self::forward_with_scratch).
    // RULE ZERO: allocates scratch and forwards, no `V` arithmetic.
    pub fn forward<V: FloatVector<Element = E>>(&self, x: &mut [V], levels: usize) {
        let mut scratch = vec![V::ZERO; x.len() / 2];
        self.forward_with_scratch(x, levels, &mut scratch);
    }

    /// [`forward`](Self::forward) with a caller's scratch buffer of at least `x.len() / 2`
    /// vectors.
    ///
    /// # Panics
    ///
    /// If `levels` exceeds [`max_levels`] for this length and border (every transformed
    /// level needs at least 2 samples, and an even count when periodic), or `scratch` is
    /// too short.
    // RULE ZERO: level driver over the dispatched `split`, `lift` and `scale_pass`, no
    // `V` arithmetic.
    pub fn forward_with_scratch<V: FloatVector<Element = E>>(&self, x: &mut [V], levels: usize, scratch: &mut [V]) {
        check_levels(x.len(), levels, self.border);
        assert!(scratch.len() >= x.len() / 2, "scratch must hold x.len() / 2 vectors");
        let mut m = x.len();
        for _ in 0..levels {
            let ns = m.div_ceil(2);
            split::<V>(&mut x[..m], scratch);
            let (s, d) = x[..m].split_at_mut(ns);
            for st in &self.steps {
                self.step::<V>(s, d, m, st, false);
            }
            scale_pass::<V>(s, d, self.ks, self.kd);
            m = ns;
        }
    }

    /// The inverse of [`forward`](Self::forward) with the same `levels`: `x` in the Mallat
    /// layout back to the signal, in place.
    ///
    /// # Panics
    ///
    /// As [`forward_with_scratch`](Self::forward_with_scratch).
    // RULE ZERO: allocates scratch and forwards, no `V` arithmetic.
    pub fn inverse<V: FloatVector<Element = E>>(&self, x: &mut [V], levels: usize) {
        let mut scratch = vec![V::ZERO; x.len() / 2];
        self.inverse_with_scratch(x, levels, &mut scratch);
    }

    /// [`inverse`](Self::inverse) with a caller's scratch buffer of at least `x.len() / 2`
    /// vectors.
    ///
    /// # Panics
    ///
    /// As [`forward_with_scratch`](Self::forward_with_scratch).
    // RULE ZERO: level driver over the dispatched `scale_pass`, `lift` and `merge`, no
    // `V` arithmetic.
    pub fn inverse_with_scratch<V: FloatVector<Element = E>>(&self, x: &mut [V], levels: usize, scratch: &mut [V]) {
        check_levels(x.len(), levels, self.border);
        assert!(scratch.len() >= x.len() / 2, "scratch must hold x.len() / 2 vectors");
        for level in (1..=levels).rev() {
            let m = approx_len(x.len(), level - 1);
            let ns = m.div_ceil(2);
            {
                let (s, d) = x[..m].split_at_mut(ns);
                scale_pass::<V>(s, d, self.inv_ks, self.inv_kd);
                for st in self.steps.iter().rev() {
                    self.step::<V>(s, d, m, st, true);
                }
            }
            merge::<V>(&mut x[..m], scratch);
        }
    }

    /// One lifting step on the bands of a level of `n` samples. `negate` runs it backwards.
    #[inline(always)]
    fn step<V:FloatVector<Element = E>>(&self, s: &mut [V], d: &mut [V], n: usize, st: &LiftingStep<E>, negate: bool) {
        let c = if negate { [-st.coefs[0], -st.coefs[1]] } else { st.coefs };
        match st.kind {
            StepKind::Predict => {
                let map = SourceMap { n, parity: 0, border: self.border };
                lift::<V>(d, s, st.offset, c, map);
            }
            StepKind::Update => {
                let map = SourceMap { n, parity: 1, border: self.border };
                lift::<V>(s, d, st.offset, c, map);
            }
        }
    }

    /// `levels` levels of the stationary (undecimated) wavelet transform of `x`: level `j`
    /// (from 1) leaves its detail band in `details[(j - 1) * n..j * n]` and the last
    /// approximation band is left in `x`, each `n = x.len()` samples long. Always circular
    /// (whatever the plan's border), on any length.
    ///
    /// At level `j` the steps run at every sample `m`, pairing `$x_m$` with
    /// `$x_{m + D}$`, `$D = 2^{j-1}$`, and reading the other band at `$m + 2 D o$`: sample
    /// `$2i$` of a level-1 band is coefficient `i` of [`forward`](Self::forward) with
    /// [`Border::Periodic`], and sample `$2i + 1$` the coefficient of the signal advanced
    /// by one sample.
    ///
    /// # Panics
    ///
    /// If `details` is not `levels * x.len()` long.
    // RULE ZERO: forwards to `swt_forward_scaled`, no `V` arithmetic.
    pub fn swt_forward<V: FloatVector<Element = E>>(&self, x: &mut [V], details: &mut [V], levels: usize) {
        self.swt_forward_scaled(x, details, levels, self.ks, self.kd);
    }

    /// The stationary transform with band scales `ks`, `kd` at every level.
    // RULE ZERO: level loop over `swt_level_forward`, no `V` arithmetic.
    fn swt_forward_scaled<V: FloatVector<Element = E>>(&self, x: &mut [V], details: &mut [V], levels: usize, ks: E, kd: E) {
        let n = x.len();
        assert_eq!(details.len(), levels * n, "details must hold levels * x.len() vectors");
        if n == 0 {
            return;
        }
        for (j, d) in details.chunks_exact_mut(n).enumerate() {
            self.swt_level_forward(x, d, dilation(j, n), ks, kd);
        }
    }

    /// One stationary level at dilation `dil < x.len()`, circular: `x` (the level's input)
    /// becomes the approximation and `d` the detail.
    // RULE ZERO: calls the dispatched `rotate_into`, `lift_circular` and `scale_pass`,
    // no `V` arithmetic.
    pub(crate) fn swt_level_forward<V: FloatVector<Element = E>>(&self, x: &mut [V], d: &mut [V], dil: usize, ks: E, kd: E) {
        rotate_into::<V>(d, x, dil);
        for st in &self.steps {
            self.swt_step::<V>(x, d, dil, st, false);
        }
        scale_pass::<V>(x, d, ks, kd);
    }

    /// One inverse stationary level `j` (from 0): `x` holds the approximation and `d` a copy
    /// of the detail band on entry. `x` holds the level's input on exit and `d` is clobbered.
    // RULE ZERO: forwards to `swt_level_inverse`, no `V` arithmetic.
    fn swt_inverse_level<V: FloatVector<Element = E>>(&self, x: &mut [V], d: &mut [V], j: usize, inv_ks: E, inv_kd: E) {
        let dil = dilation(j, x.len());
        self.swt_level_inverse(x, d, dil, inv_ks, inv_kd);
    }

    /// The inverse of [`swt_level_forward`](Self::swt_level_forward) given the inverse scales.
    // RULE ZERO: calls the dispatched `scale_pass`, `lift_circular` and
    // `average_rotated`, no `V` arithmetic.
    pub(crate) fn swt_level_inverse<V: FloatVector<Element = E>>(&self, x: &mut [V], d: &mut [V], dil: usize, inv_ks: E, inv_kd: E) {
        let n = x.len();
        scale_pass::<V>(x, d, inv_ks, inv_kd);
        for st in self.steps.iter().rev() {
            self.swt_step::<V>(x, d, dil, st, true);
        }
        // x_m from the even role (x) and from the odd role (d at m - D).
        average_rotated::<V>(x, d, n - dil);
    }

    /// The stationary band scales and their inverses, `[ks, kd, 1/ks, 1/kd]`, as
    /// [`swt_forward`](Self::swt_forward) (or, with `modwt`, [`modwt_forward`](Self::modwt_forward)) uses them.
    #[thermite::no_panic]
    pub(crate) fn stationary_scales(&self, modwt: bool) -> [E; 4] {
        if modwt {
            let r = frac_1_sqrt2::<E>();
            let (iks, ikd) = self.modwt_inverse_scales();
            [self.ks * r, self.kd * r, iks, ikd]
        } else {
            [self.ks, self.kd, self.inv_ks, self.inv_kd]
        }
    }

    /// The inverse of [`swt_forward`](Self::swt_forward): from the approximation in `x`
    /// and the `levels` detail bands, the signal, in place. Each level averages the two
    /// estimates of every sample (from the band where it is the even sample and the one
    /// where it is the odd sample), which reconstructs exactly from unmodified bands and
    /// is the least-squares inverse after thresholding, as PyWavelets' `iswt`. Allocates a
    /// scratch band of `x.len()` vectors.
    ///
    /// # Panics
    ///
    /// As [`swt_forward`](Self::swt_forward).
    // RULE ZERO: allocates scratch and forwards, no `V` arithmetic.
    pub fn swt_inverse<V: FloatVector<Element = E>>(&self, x: &mut [V], details: &[V], levels: usize) {
        let mut scratch = vec![V::ZERO; x.len()];
        self.swt_inverse_with_scratch(x, details, levels, &mut scratch);
    }

    /// [`swt_inverse`](Self::swt_inverse) with a caller's scratch band of at least
    /// `x.len()` vectors.
    ///
    /// # Panics
    ///
    /// As [`swt_forward`](Self::swt_forward), or if `scratch` is too short.
    // RULE ZERO: level loop over `swt_inverse_level` plus copies, no `V` arithmetic.
    pub fn swt_inverse_with_scratch<V: FloatVector<Element = E>>(&self, x: &mut [V], details: &[V], levels: usize, scratch: &mut [V]) {
        let n = x.len();
        assert_eq!(details.len(), levels * n, "details must hold levels * x.len() vectors");
        assert!(scratch.len() >= n, "scratch must hold x.len() vectors");
        if n == 0 {
            return;
        }
        let d = &mut scratch[..n];
        for (j, band) in details.chunks_exact(n).enumerate().rev() {
            d.copy_from_slice(band);
            self.swt_inverse_level(x, d, j, self.inv_ks, self.inv_kd);
        }
    }

    /// `levels` levels of the maximal overlap discrete wavelet transform (MODWT) of `x`
    /// (D. B. Percival and A. T. Walden, "Wavelet Methods for Time Series Analysis",
    /// Cambridge University Press, 2000, chapter 5): the stationary transform of
    /// [`swt_forward`](Self::swt_forward) with both band scales divided by `$\sqrt2$` at
    /// every level, in the same layout (level `j` detail `$W_j$` in
    /// `details[(j - 1) * n..j * n]`, the approximation `$V_J$` left in `x`). Circular, any
    /// length.
    ///
    /// With [`Normalization::Sqrt2`] the level filters have lowpass DC gain 1 and highpass
    /// Nyquist gain 1, and for the orthogonal wavelets (Haar, db2) the transform preserves
    /// energy exactly:
    ///
    /// ```math
    /// \lVert x \rVert^2 = \sum_{j=1}^{J} \lVert W_j \rVert^2 + \lVert V_J \rVert^2 .
    /// ```
    ///
    /// The biorthogonal wavelets give a perfectly invertible redundant transform that does
    /// not preserve energy.
    ///
    /// # Alignment
    ///
    /// The bands equal PyWavelets' `swt(x, w, level, norm=True, trim_approx=True)` index for
    /// index (with the detail signs of [`Dwt`]'s notes: the negative for `haar`, `bior2.2`,
    /// `bior4.4`). Against Percival and Walden's causal filters,
    /// `$W_{j,t} = \sum_l \tilde h_{j,l} x_{t-l \bmod n}$`: Haar gives
    /// `$W_j[t] = W^{PW}_{j,\,t + 2^j - 1}$` and `$V_J[t] = V^{PW}_{J,\,t + 2^J - 1}$`. Db2
    /// is their transform with the D(4) filters _time reversed_ (the phase PyWavelets uses),
    /// `$W_j[t] = -W'_{j,\,t + 2^{j+1} - 2}$`, `$V_J[t] = V'_{J,\,t + 2^{J+1} - 2}$`, indices mod `n`.
    /// The multiresolution analysis ([`modwt_mra`](Self::modwt_mra)) does not depend on the
    /// alignment.
    ///
    /// # Panics
    ///
    /// If `details` is not `levels * x.len()` long.
    // RULE ZERO: scalar scales, then `swt_forward_scaled`, no `V` arithmetic.
    pub fn modwt_forward<V: FloatVector<Element = E>>(&self, x: &mut [V], details: &mut [V], levels: usize) {
        let r = frac_1_sqrt2::<E>();
        self.swt_forward_scaled(x, details, levels, self.ks * r, self.kd * r);
    }

    /// The MODWT with Percival and Walden's reflection boundary (section 5.11): the
    /// [`modwt_forward`](Self::modwt_forward) of the `2n` samples `$x_0 .. x_{n-1}, x_{n-1} ..
    /// x_0$`, which avoids the circular jump between the ends. `approx` (`2n` vectors) gets
    /// `$V_J$` and `details` (`levels * 2n`) the `$W_j$`. [`modwt_inverse`](Self::modwt_inverse)
    /// and [`modwt_mra`](Self::modwt_mra) on them give the extended signal, whose first `n`
    /// samples are `x`. Orthogonal wavelets preserve `$2 \lVert x \rVert^2$`.
    ///
    /// # Panics
    ///
    /// If `approx` is not `2 * x.len()` or `details` not `levels * 2 * x.len()` long.
    // RULE ZERO: copies, then `modwt_forward`, no `V` arithmetic.
    pub fn modwt_forward_reflection<V: FloatVector<Element = E>>(&self, x: &[V], approx: &mut [V], details: &mut [V], levels: usize) {
        let n = x.len();
        assert_eq!(approx.len(), 2 * n, "approx must hold 2 * x.len() vectors");
        let (head, tail) = approx.split_at_mut(n);
        head.copy_from_slice(x);
        for (t, &v) in tail.iter_mut().zip(x.iter().rev()) {
            *t = v;
        }
        self.modwt_forward(approx, details, levels);
    }

    /// The inverse of [`modwt_forward`](Self::modwt_forward): from `$V_J$` in `x` and the
    /// detail bands, the signal, in place. For the orthogonal wavelets this is the
    /// transpose of the forward transform (Percival and Walden's inverse pyramid), for all
    /// it is exact on unmodified bands. Allocates a scratch band of `x.len()` vectors.
    ///
    /// # Panics
    ///
    /// As [`modwt_forward`](Self::modwt_forward).
    // RULE ZERO: allocates scratch and forwards, no `V` arithmetic.
    pub fn modwt_inverse<V: FloatVector<Element = E>>(&self, x: &mut [V], details: &[V], levels: usize) {
        let mut scratch = vec![V::ZERO; x.len()];
        self.modwt_inverse_with_scratch(x, details, levels, &mut scratch);
    }

    /// [`modwt_inverse`](Self::modwt_inverse) with a caller's scratch band of at least
    /// `x.len()` vectors.
    ///
    /// # Panics
    ///
    /// As [`modwt_forward`](Self::modwt_forward), or if `scratch` is too short.
    // RULE ZERO: level loop over `swt_inverse_level` plus copies, no `V` arithmetic.
    pub fn modwt_inverse_with_scratch<V: FloatVector<Element = E>>(&self, x: &mut [V], details: &[V], levels: usize, scratch: &mut [V]) {
        let n = x.len();
        assert_eq!(details.len(), levels * n, "details must hold levels * x.len() vectors");
        assert!(scratch.len() >= n, "scratch must hold x.len() vectors");
        if n == 0 {
            return;
        }
        let (iks, ikd) = self.modwt_inverse_scales();
        let d = &mut scratch[..n];
        for (j, band) in details.chunks_exact(n).enumerate().rev() {
            d.copy_from_slice(band);
            self.swt_inverse_level(x, d, j, iks, ikd);
        }
    }

    /// The MODWT multiresolution analysis (Percival and Walden, section 5.5): from the
    /// output of [`modwt_forward`](Self::modwt_forward) (`approx` = `$V_J$`, `details` =
    /// `$W_1 .. W_J$`), the details `$D_j$` (the inverse of `$W_j$` alone) into
    /// `mra[(j - 1) * n..j * n]` and the smooth `$S_J$` (the inverse of `$V_J$` alone) into
    /// `mra[levels * n..]`. They sum to the signal, `$x = \sum_j D_j + S_J$`, and do not
    /// depend on the alignment of the coefficients. For the orthogonal wavelets `$D_j$` is
    /// the projection `$\mathcal W_j^T \mathcal W_j x$`. Allocates a scratch band of `n`
    /// vectors.
    ///
    /// # Panics
    ///
    /// If `details` is not `levels * n` or `mra` not `(levels + 1) * n` long, `n = approx.len()`.
    // RULE ZERO: allocates scratch and forwards, no `V` arithmetic.
    pub fn modwt_mra<V: FloatVector<Element = E>>(&self, approx: &[V], details: &[V], levels: usize, mra: &mut [V]) {
        let mut scratch = vec![V::ZERO; approx.len()];
        self.modwt_mra_with_scratch(approx, details, levels, mra, &mut scratch);
    }

    /// [`modwt_mra`](Self::modwt_mra) with a caller's scratch band of at least `approx.len()`
    /// vectors.
    ///
    /// # Panics
    ///
    /// As [`modwt_mra`](Self::modwt_mra), or if `scratch` is too short.
    // RULE ZERO: level loops over `swt_inverse_level` plus fills and copies, no `V`
    // arithmetic.
    pub fn modwt_mra_with_scratch<V: FloatVector<Element = E>>(&self, approx: &[V], details: &[V], levels: usize, mra: &mut [V], scratch: &mut [V]) {
        let n = approx.len();
        assert_eq!(details.len(), levels * n, "details must hold levels * approx.len() vectors");
        assert_eq!(mra.len(), (levels + 1) * n, "mra must hold (levels + 1) * approx.len() vectors");
        assert!(scratch.len() >= n, "scratch must hold approx.len() vectors");
        if n == 0 {
            return;
        }
        let (iks, ikd) = self.modwt_inverse_scales();
        let d = &mut scratch[..n];
        for (j, out) in mra.chunks_exact_mut(n).enumerate() {
            // D_{j+1}: W_{j+1} alone, from level j + 1 down. S_J: V_J alone, from level J.
            if j < levels {
                out.fill(V::ZERO);
                d.copy_from_slice(&details[j * n..(j + 1) * n]);
            } else {
                out.copy_from_slice(approx);
                if levels == 0 {
                    continue;
                }
                d.fill(V::ZERO);
            }
            let top = j.min(levels - 1);
            for k in (0..=top).rev() {
                if k < top {
                    d.fill(V::ZERO);
                }
                self.swt_inverse_level(out, d, k, iks, ikd);
            }
        }
    }

    #[thermite::no_panic]
    fn modwt_inverse_scales(&self) -> (E, E) {
        let r = sqrt2::<E>();
        (self.inv_ks * r, self.inv_kd * r)
    }

    #[inline(always)]
    fn swt_step<V: FloatVector<Element = E>>(&self, s: &mut [V], d: &mut [V], dil: usize, st: &LiftingStep<E>, negate: bool) {
        let c = if negate { [-st.coefs[0], -st.coefs[1]] } else { st.coefs };
        let n = s.len();
        let (r0, r1) = (circular_offset(dil, st.offset, n), circular_offset(dil, st.offset + 1, n));
        match st.kind {
            StepKind::Predict => lift_circular::<V>(d, s, [r0, r1], c),
            StepKind::Update => lift_circular::<V>(s, d, [r0, r1], c),
        }
    }
}

/// The approximation band's length after `levels` levels on `n` samples (`n` halved,
/// rounding up, `levels` times).
pub const fn approx_len(n: usize, levels: usize) -> usize {
    let mut m = n;
    let mut l = 0;
    while l < levels {
        m = m.div_ceil(2);
        l += 1;
    }
    m
}

/// Where level `level` (from 1) leaves its detail band in the Mallat layout of `n`
/// samples: `approx_len(n, level)..approx_len(n, level - 1)`.
///
/// # Panics
///
/// If `level` is 0.
pub const fn detail_range(n: usize, level: usize) -> Range<usize> {
    assert!(level >= 1, "levels count from 1");
    approx_len(n, level)..approx_len(n, level - 1)
}

/// The most levels [`Dwt::forward`] takes on `n` samples: while the approximation has at
/// least 2 samples, and an even number when periodic.
pub const fn max_levels(n: usize, border: Border) -> usize {
    let mut m = n;
    let mut l = 0;
    while m >= 2 && (matches!(border, Border::Symmetric) || m.is_multiple_of(2)) {
        m = m.div_ceil(2);
        l += 1;
    }
    l
}

#[inline(always)]
#[thermite::no_panic]
fn sqrt2<E: FloatElement>() -> E {
    const_element!(ratio <E>: 6369051672525773 / 4503599627370496)
}

#[inline(always)]
#[thermite::no_panic]
fn frac_1_sqrt2<E: FloatElement>() -> E {
    const_element!(ratio <E>: 6369051672525773 / 9007199254740992)
}

pub(crate) fn check_levels(n: usize, levels: usize, border: Border) {
    assert!(levels <= max_levels(n, border), "too many levels for this length and border");
}

/// The dilation `$2^j$` of SWT level `j + 1`, reduced mod `n` (taps at `m + 2 D o`
/// only matter mod `n`).
#[thermite::no_panic]
fn dilation(j: usize, n: usize) -> usize {
    let mut d = 1 % n;
    for _ in 0..j {
        d = 2 * d % n;
    }
    d
}

/// `$2 D o \bmod n$`: where an SWT tap at offset `o` reads, relative to the sample.
fn circular_offset(dil: usize, o: isize, n: usize) -> usize {
    let o = o.rem_euclid(n as isize) as u128;
    (2 * dil as u128 * o % n as u128) as usize
}

/// How a step maps an index of the band it reads that falls outside it.
#[derive(Clone, Copy)]
pub(crate) struct SourceMap {
    /// Samples in the level.
    pub(crate) n: usize,
    /// 0 when the step reads `s` (positions `2j`), 1 for `d` (`2j + 1`).
    pub(crate) parity: usize,
    pub(crate) border: Border,
}

impl SourceMap {
    #[inline(always)]
    pub(crate) fn index(self, j: isize, len: usize) -> usize {
        match self.border {
            Border::Periodic => j.rem_euclid(len as isize) as usize,
            Border::Symmetric => (reflect(2 * j + self.parity as isize, self.n) - self.parity) / 2,
        }
    }
}

/// Whole-sample reflection of position `k` into `0..n` (period `2(n - 1)`), preserving the
/// parity of `k`.
#[inline(always)]
fn reflect(k: isize, n: usize) -> usize {
    if n < 2 {
        return 0;
    }
    let p = 2 * (n as isize - 1);
    let k = k.rem_euclid(p);
    (if k > n as isize - 1 { p - k } else { k }) as usize
}

/// The first and one-past-last `i` of `t` (length `nt`) whose taps `i + o` and, for two
/// taps, `i + o + 1` stay inside a band of length `nu`.
#[inline(always)]
pub(crate) fn interior(nt: usize, nu: usize, o: isize, taps: isize) -> (usize, usize) {
    let lo = (-o).clamp(0, nt as isize);
    let hi = (nu as isize - o - (taps - 1)).clamp(lo, nt as isize);
    (lo as usize, hi as usize)
}

/// `$t_i \mathrel{+}= c_0 u_{i+o} + c_1 u_{i+o+1}$`, border indices through `map`.
#[thermite::dispatch(V, outline)]
fn lift<V: FloatVector>(t: &mut [V], u: &[V], o: isize, c: [V::Element; 2], map: SourceMap) {
    let two = c[1] != V::Element::ZERO;
    let (nt, nu) = (t.len(), u.len());
    let (lo, hi) = interior(nt, nu, o, if two { 2 } else { 1 });
    let (c0, c1) = (V::splat(c[0]), V::splat(c[1]));
    if hi > lo {
        let len = hi - lo;
        let a0 = (lo as isize + o) as usize;
        let ti = &mut t[lo..hi];
        let ua = &u[a0..a0 + len];
        if !two {
            for (t, &a) in ti.iter_mut().zip(ua) {
                *t = a.mul_adde(c0, *t);
            }
        } else {
            let ub = &u[a0 + 1..a0 + 1 + len];
            if c[0] == c[1] {
                for ((t, &a), &b) in ti.iter_mut().zip(ua).zip(ub) {
                    *t = (a + b).mul_adde(c0, *t);
                }
            } else {
                for ((t, &a), &b) in ti.iter_mut().zip(ua).zip(ub) {
                    *t = a.mul_adde(c0, b.mul_adde(c1, *t));
                }
            }
        }
    }
    for i in (0..lo).chain(hi..nt) {
        let j = i as isize + o;
        let mut acc = u[map.index(j, nu)].mul_adde(c0, t[i]);
        if two {
            acc = u[map.index(j + 1, nu)].mul_adde(c1, acc);
        }
        t[i] = acc;
    }
}

/// `$t_m \mathrel{+}= c_0 u_{(m + r_0) \bmod n} + c_1 u_{(m + r_1) \bmod n}$` for
/// `r_k < n`, in at most three straight runs between the wrap points.
#[thermite::dispatch(V, outline)]
fn lift_circular<V: FloatVector>(t: &mut [V], u: &[V], r: [usize; 2], c: [V::Element; 2]) {
    let n = t.len();
    let two = c[1] != V::Element::ZERO;
    let (c0, c1) = (V::splat(c[0]), V::splat(c[1]));
    let (w0, w1) = (n - r[0], if two { n - r[1] } else { n });
    let (b1, b2) = (w0.min(w1), w0.max(w1));
    for (a, b) in [(0, b1), (b1, b2), (b2, n)] {
        if b <= a {
            continue;
        }
        let len = b - a;
        let s0 = (a + r[0]) % n;
        let ti = &mut t[a..b];
        let ua = &u[s0..s0 + len];
        if two {
            let s1 = (a + r[1]) % n;
            let ub = &u[s1..s1 + len];
            for ((t, &x), &y) in ti.iter_mut().zip(ua).zip(ub) {
                *t = x.mul_adde(c0, y.mul_adde(c1, *t));
            }
        } else {
            for (t, &x) in ti.iter_mut().zip(ua) {
                *t = x.mul_adde(c0, *t);
            }
        }
    }
}

/// `$s \mathrel{*}= k_s$`, `$d \mathrel{*}= k_d$`, skipping unit scales.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn scale_pass<V: FloatVector>(s: &mut [V], d: &mut [V], ks: V::Element, kd: V::Element) {
    for (band, k) in [(s, ks), (d, kd)] {
        if k != V::Element::ONE {
            let k = V::splat(k);
            for v in band.iter_mut() {
                *v *= k;
            }
        }
    }
}

/// `d[m] = x[(m + dil) mod n]`: the odd-role samples of an SWT level.
#[thermite::dispatch(V, outline)]
fn rotate_into<V: GenericVector>(d: &mut [V], x: &[V], dil: usize) {
    let n = x.len();
    d[..n - dil].copy_from_slice(&x[dil..]);
    d[n - dil..].copy_from_slice(&x[..dil]);
}

/// `x[m] = (x[m] + d[(m + r) mod n]) / 2`.
#[thermite::dispatch(V, outline)]
fn average_rotated<V: FloatVector>(x: &mut [V], d: &[V], r: usize) {
    let n = x.len();
    let r = r % n;
    let (xa, xb) = x.split_at_mut(n - r);
    for (v, &e) in xa.iter_mut().zip(&d[r..]) {
        *v = (*v + e) * V::HALF;
    }
    for (v, &e) in xb.iter_mut().zip(&d[..r]) {
        *v = (*v + e) * V::HALF;
    }
}

/// Even samples to the front of `x`, odd samples after them (the lazy wavelet).
#[thermite::dispatch(V, outline)]
fn split<V: GenericVector>(x: &mut [V], scratch: &mut [V]) {
    let n = x.len();
    let (ns, nd) = (n.div_ceil(2), n / 2);
    let odd = &mut scratch[..nd];
    for (i, o) in odd.iter_mut().enumerate() {
        *o = x[2 * i + 1];
    }
    // Ascending is safe in place: 2i >= i.
    for i in 1..ns {
        x[i] = x[2 * i];
    }
    x[ns..].copy_from_slice(odd);
}

/// The inverse of [`split`].
#[thermite::dispatch(V, outline)]
fn merge<V: GenericVector>(x: &mut [V], scratch: &mut [V]) {
    let n = x.len();
    let (ns, nd) = (n.div_ceil(2), n / 2);
    let odd = &mut scratch[..nd];
    odd.copy_from_slice(&x[ns..]);
    // Descending is safe in place: 2i >= i.
    for i in (1..ns).rev() {
        x[2 * i] = x[i];
    }
    for (i, &o) in odd.iter().enumerate() {
        x[2 * i + 1] = o;
    }
}

/// `levels` levels of the reversible integer LeGall 5/3 transform of JPEG 2000 (ISO/IEC
/// 15444-1 Annex F) in place, lanes = channels, into the Mallat layout of [`Dwt::forward`]:
///
/// ```math
/// d_i = x_{2i+1} - \Bigl\lfloor \frac{x_{2i} + x_{2i+2}}{2} \Bigr\rfloor, \qquad
/// s_i = x_{2i} + \Bigl\lfloor \frac{d_{i-1} + d_i + 2}{4} \Bigr\rfloor,
/// ```
///
/// with the borders of [`Dwt`]. Integer to integer and exactly invertible by
/// [`legall53_inverse_int`] (barring overflow: the bands grow by at most two bits per
/// level). Allocates a scratch buffer of `x.len() / 2` vectors.
///
/// # Panics
///
/// As [`Dwt::forward_with_scratch`].
// RULE ZERO: level driver over the dispatched `split` and `lift53_int`, no `V`
// arithmetic.
pub fn legall53_forward_int<V: SignedIntegerVector>(x: &mut [V], levels: usize, border: Border) {
    check_levels(x.len(), levels, border);
    let mut scratch = vec![V::ZERO; x.len() / 2];
    let mut m = x.len();
    for _ in 0..levels {
        let ns = m.div_ceil(2);
        split::<V>(&mut x[..m], &mut scratch);
        let (s, d) = x[..m].split_at_mut(ns);
        lift53_int::<V>(s, d, m, border, false);
        m = ns;
    }
}

/// The inverse of [`legall53_forward_int`] with the same `levels` and `border`.
///
/// # Panics
///
/// As [`Dwt::forward_with_scratch`].
// RULE ZERO: level driver over the dispatched `lift53_int` and `merge`, no `V`
// arithmetic.
pub fn legall53_inverse_int<V: SignedIntegerVector>(x: &mut [V], levels: usize, border: Border) {
    check_levels(x.len(), levels, border);
    let mut scratch = vec![V::ZERO; x.len() / 2];
    for level in (1..=levels).rev() {
        let m = approx_len(x.len(), level - 1);
        let ns = m.div_ceil(2);
        {
            let (s, d) = x[..m].split_at_mut(ns);
            lift53_int::<V>(s, d, m, border, true);
        }
        merge::<V>(&mut x[..m], &mut scratch);
    }
}

/// Both integer 5/3 steps of one level (backwards, update first, when `inverse`).
#[thermite::dispatch(V, outline)]
fn lift53_int<V: SignedIntegerVector>(s: &mut [V], d: &mut [V], n: usize, border: Border, inverse: bool) {
    let pmap = SourceMap { n, parity: 0, border };
    let umap = SourceMap { n, parity: 1, border };
    if !inverse {
        predict53_int(d, s, pmap, true);
        update53_int(s, d, umap, false);
    } else {
        update53_int(s, d, umap, true);
        predict53_int(d, s, pmap, false);
    }
}

/// `$\lfloor (a + b) / 2 \rfloor$`.
#[inline(always)]
#[thermite::no_panic]
fn half_sum<V: SignedIntegerVector>(a: V, b: V) -> V {
    (a + b).srai::<1>()
}

/// `$\lfloor (a + b + 2) / 4 \rfloor$`.
#[inline(always)]
#[thermite::no_panic]
fn quarter_sum<V: SignedIntegerVector>(a: V, b: V) -> V {
    (a + b + V::TWO).srai::<2>()
}

/// `a - b` when `sub`, else `a + b`.
#[inline(always)]
#[thermite::no_panic]
fn pm<V: SignedIntegerVector>(a: V, b: V, sub: bool) -> V {
    if sub { a - b } else { a + b }
}

/// `$d_i \mathrel{-}= \lfloor (s_i + s_{i+1}) / 2 \rfloor$` (`+=` when not `sub`).
#[inline(always)]
fn predict53_int<V: SignedIntegerVector>(d: &mut [V], s: &[V], map: SourceMap, sub: bool) {
    let (nd, ns) = (d.len(), s.len());
    let (lo, hi) = interior(nd, ns, 0, 2);
    for ((t, &a), &b) in d[lo..hi].iter_mut().zip(&s[lo..hi]).zip(&s[lo + 1..hi + 1]) {
        *t = pm(*t, half_sum(a, b), sub);
    }
    for i in hi..nd {
        let j = i as isize;
        d[i] = pm(d[i], half_sum(s[map.index(j, ns)], s[map.index(j + 1, ns)]), sub);
    }
}

/// `$s_i \mathrel{+}= \lfloor (d_{i-1} + d_i + 2) / 4 \rfloor$` (`-=` when `sub`).
#[inline(always)]
fn update53_int<V: SignedIntegerVector>(s: &mut [V], d: &[V], map: SourceMap, sub: bool) {
    let (ns, nd) = (s.len(), d.len());
    let (lo, hi) = interior(ns, nd, -1, 2);
    for ((t, &a), &b) in s[lo..hi].iter_mut().zip(&d[lo - 1..hi - 1]).zip(&d[lo..hi]) {
        *t = pm(*t, quarter_sum(a, b), sub);
    }
    for i in (0..lo).chain(hi..ns) {
        let j = i as isize - 1;
        s[i] = pm(s[i], quarter_sum(d[map.index(j, nd)], d[map.index(j + 1, nd)]), sub);
    }
}
