#![allow(clippy::needless_range_loop)]

use thermite::prelude::*;
use thermite_audio::spatial::ambisonics::{
    Decoder, Encoder, decode_block, encode_block, max_re_frame, max_re_weight, virtual_mic,
};

/// Third-order SN3D, ACN order, no Condon-Shortley phase, written out from the
/// AmbiX / SN3D definition table (Nachbar et al., "AmbiX - A Suggested Ambisonics
/// Format", 2011) in Cartesian form.
fn sn3d_reference([x, y, z]: [f64; 3]) -> [f64; 16] {
    let s3 = 3f64.sqrt();
    let s15 = 15f64.sqrt();
    let s58 = (5.0f64 / 8.0).sqrt();
    let s38 = (3.0f64 / 8.0).sqrt();
    [
        1.0,
        y,
        z,
        x,
        s3 * x * y,
        s3 * y * z,
        0.5 * (3.0 * z * z - 1.0),
        s3 * x * z,
        0.5 * s3 * (x * x - y * y),
        s58 * y * (3.0 * x * x - y * y),
        s15 * x * y * z,
        s38 * y * (5.0 * z * z - 1.0),
        0.5 * z * (5.0 * z * z - 3.0),
        s38 * x * (5.0 * z * z - 1.0),
        0.5 * s15 * z * (x * x - y * y),
        s58 * x * (x * x - 3.0 * y * y),
    ]
}

fn normalize(d: [f64; 3]) -> [f64; 3] {
    let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    [d[0] / n, d[1] / n, d[2] / n]
}

/// `count` unit directions: the axes, then a deterministic spread.
fn directions(count: usize) -> Vec<[f64; 3]> {
    (0..count)
        .map(|q| match q {
            0 => [1.0, 0.0, 0.0],
            1 => [0.0, 1.0, 0.0],
            2 => [0.0, 0.0, 1.0],
            _ => {
                let a = q as f64;
                normalize([(a * 1.3).sin(), (a * 0.7).cos(), 0.6 - 0.09 * a])
            }
        })
        .collect()
}

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// Packed `[G][16]` weight rows for `dirs`, encoded `V::LANES` sources per call
/// (the last call ragged unless `LANES` divides `G`).
macro_rules! encode_rows {
    ($v:ty, $e:ty, $dirs:expr) => {{
        let dirs: &[[f64; 3]] = $dirs;
        let lanes = <$v>::LANES;
        let enc = Encoder::<$v, 3, 16>::new();
        let mut rows = vec![0.0 as $e; 16 * dirs.len()];
        for (chunk, out) in dirs.chunks(lanes).zip(rows.chunks_mut(16 * lanes)) {
            // Unused lanes get +x, a valid unit vector whose rows are not written.
            let col = |i: usize| <$v>::from_slice(&(0..lanes).map(|q| chunk.get(q).map_or((i == 0) as u8 as $e, |d| d[i] as $e)).collect::<Vec<$e>>());
            enc.encode(col(0), col(1), col(2), out);
        }
        rows
    }};
}

/// Encoder correctness at a voice width: rows against the SN3D table.
macro_rules! encoder_suite {
    ($name:ident, $v:ty, $e:ty, $tol:expr) => {
        #[test]
        fn $name() {
            // 37 sources: ragged at every lane count.
            let dirs = directions(37);
            let rows = encode_rows!($v, $e, &dirs);
            for (q, d) in dirs.iter().enumerate() {
                let r = sn3d_reference(*d);
                for c in 0..16 {
                    let got = rows[q * 16 + c] as f64;
                    assert!(
                        (got - r[c]).abs() < $tol,
                        "source {q} channel {c}: {got} vs {}",
                        r[c]
                    );
                }
            }
        }
    };
}

encoder_suite!(encoder_scalar_f32x4, thermite::backend::scalar::f32x4, f32, 2e-6);
encoder_suite!(encoder_scalar_f32x8, thermite::backend::scalar::f32x8, f32, 2e-6);
encoder_suite!(encoder_scalar_f32x16, thermite::backend::scalar::f32x16, f32, 2e-6);
encoder_suite!(encoder_scalar_f64x4, thermite::backend::scalar::f64x4, f64, 1e-13);
encoder_suite!(encoder_scalar_f64x16, thermite::backend::scalar::f64x16, f64, 1e-13);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
encoder_suite!(encoder_x86_v3_f32x8, thermite::backend::x86_v3::f32x8, f32, 2e-6);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
encoder_suite!(encoder_x86_v3_f64x4, thermite::backend::x86_v3::f64x4, f64, 1e-13);

/// Mixing and decoding over 16-channel frames `F`.
macro_rules! frame_suite {
    ($name:ident, $f:ty, $e:ty, $tol:expr) => {
        mod $name {
            use super::*;

            type F = $f;
            const TOL: f64 = $tol;

            #[test]
            fn encode_block_matches_naive() {
                const G: usize = 5;
                let dirs = directions(G);
                let w = encode_rows!(F, $e, &dirs);

                // Lengths cover empty, under one unrolled pass, ragged, and whole passes.
                for len in [0, 3, 9, 37, 64] {
                    let src = noise(len * G, 7);
                    let start = noise(len * 16, 9);
                    let src_e: Vec<$e> = src.iter().map(|&s| s as $e).collect();
                    let mut bus: Vec<$e> = start.iter().map(|&s| s as $e).collect();

                    encode_block::<F>(&w, &src_e, &mut bus);

                    for t in 0..len {
                        for c in 0..16 {
                            let mut want = start[t * 16 + c];
                            for g in 0..G {
                                want += src[t * G + g] * sn3d_reference(dirs[g])[c];
                            }
                            let got = bus[t * 16 + c] as f64;
                            assert!((got - want).abs() < 8.0 * TOL, "len {len} t {t} c {c}: {got} vs {want}");
                        }
                    }
                }
            }

            #[test]
            fn decode_virtual_cardioids() {
                // A cardioid aimed along a sees a source along s at 0.5 * (1 + a.s).
                let aims = [[0.0, 1.0, 0.0], [0.6, 0.0, 0.8]];
                let rows = aims.map(|a| virtual_mic::<F>(a.map(|v| v as $e), 0.5));
                let dec = Decoder::<F, 16>::from_rows(&rows);

                // Bus sample t = source t's weight row: one unit impulse per direction.
                let dirs = directions(16);
                let bus = encode_rows!(F, $e, &dirs);
                let mut out = vec![0.0 as $e; bus.len()];
                decode_block::<F, 16>(&dec, &bus, &mut out);

                for (t, s) in dirs.iter().enumerate() {
                    for (r, a) in aims.iter().enumerate() {
                        let want = 0.5 * (1.0 + a[0] * s[0] + a[1] * s[1] + a[2] * s[2]);
                        let got = out[t * 16 + r] as f64;
                        assert!((got - want).abs() < TOL, "source {t} output {r}: {got} vs {want}");
                    }
                    for r in 2..16 {
                        assert_eq!(out[t * 16 + r] as f64, 0.0, "unused output {r} not silent");
                    }
                }
            }

            #[test]
            fn max_re_frame_lanes() {
                let f = max_re_frame::<F, 3>();
                for c in 0..16 {
                    let l = (c as f64).sqrt().floor() as usize;
                    assert_eq!(f.extractv(c), max_re_weight::<$e>(3, l), "lane {c}");
                }
            }
        }
    };
}

frame_suite!(frames_scalar_f32x16, thermite::backend::scalar::f32x16, f32, 2e-6);
frame_suite!(frames_scalar_f64x16, thermite::backend::scalar::f64x16, f64, 1e-13);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
frame_suite!(frames_x86_v3_f32x16, thermite::backend::x86_v3::f32x16, f32, 2e-6);

#[test]
fn max_re_weights_are_legendre_at_largest_root() {
    // Order 1: r_E = 1/sqrt(3), the root of P_2. Order 2: r_E = sqrt(3/5), root of P_3,
    // so a_2 = (3 * 3/5 - 1) / 2 = 2/5.
    let tol = 1e-15;
    assert!((max_re_weight::<f64>(1, 1) - 1.0 / 3f64.sqrt()).abs() < tol);
    assert!((max_re_weight::<f64>(2, 1) - 0.6f64.sqrt()).abs() < tol);
    assert!((max_re_weight::<f64>(2, 2) - 0.4).abs() < tol);

    // Order 3, from mpmath: r_E = findroot(legendre(4, t), 0.86), a_l = legendre(l, r_E).
    let want = [1.0, 0.861136311594052575, 0.612333620718713812, 0.304746984955206191];
    for l in 0..4 {
        let got = max_re_weight::<f64>(3, l);
        assert!((got - want[l]).abs() < 1e-15, "l = {l}: {got}");
    }
    assert_eq!(max_re_weight::<f64>(0, 0), 1.0);
}

/// The encoder over `Dual` voices: each channel's gradient with respect to the source
/// position's x coordinate, through `dir = p / |p|`, against a central difference.
#[test]
fn dual_encode_gradient() {
    use thermite_dual::Dual;
    type P = thermite::backend::scalar::f64x4;
    type D = Dual<P, 1>;

    // Positions at varied distances, so the normalization matters.
    let pos: Vec<[f64; 3]> = directions(4)
        .iter()
        .enumerate()
        .map(|(q, d)| d.map(|v| v * (1.5 + q as f64)))
        .collect();
    let col = |i: usize| P::from_slice(&pos.iter().map(|p| p[i]).collect::<Vec<_>>());
    let (px, py, pz) = (
        D {
            re: col(0),
            dual: [P::ONE],
        },
        D {
            re: col(1),
            dual: [P::ZERO],
        },
        D {
            re: col(2),
            dual: [P::ZERO],
        },
    );
    let inv = D::ONE / (px * px + py * py + pz * pz).sqrt();

    let mut rows = vec![Dual::<f64, 1>::default(); 4 * 16];
    Encoder::<D, 3, 16>::new().encode(px * inv, py * inv, pz * inv, &mut rows);

    let h = 1e-6;
    for (q, p) in pos.iter().enumerate() {
        let hi = sn3d_reference(normalize([p[0] + h, p[1], p[2]]));
        let lo = sn3d_reference(normalize([p[0] - h, p[1], p[2]]));
        let at = sn3d_reference(normalize(*p));
        for c in 0..16 {
            let want = (hi[c] - lo[c]) / (2.0 * h);
            let row = rows[q * 16 + c];
            assert!((row.re - at[c]).abs() < 1e-13, "source {q} channel {c} value");
            assert!(
                (row.dual[0] - want).abs() < 1e-7,
                "source {q} channel {c}: d/dx {} vs {want}",
                row.dual[0]
            );
        }
    }
}

// ---- rotation ----

/// `r v` for a row-major 3 x 3 `r`.
fn apply3(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2])
}

/// The defining property `M Y(d) = Y(R d)`, with `Y` the hand-written SN3D table: for
/// rotations about every axis and combined, at 60 directions. Each `Y` entry is a
/// polynomial of degree at most 3 in a unit vector (values up to ~2) and `M`'s entries
/// come from a short recurrence, so the rounding error is a few hundred ulps of 1 at
/// most: `1e-12` leaves orders of margin while any wrong sign or index is O(1).
#[test]
fn sh_rotation_rotates_encoding() {
    use thermite_audio::spatial::rotation::{head_rotation, sh_rotation};
    let angles = [
        (0.7, 0.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 0.0, -0.9),
        (2.1, -0.4, 1.3),
        (-2.9, 1.2, 0.3),
        (3.0, 1.5, -2.5),
    ];
    for (yaw, pitch, roll) in angles {
        let r = head_rotation(yaw, pitch, roll);
        let m = sh_rotation::<f64, 3, 16>(r);
        for d in directions(60) {
            let (y, want) = (sn3d_reference(d), sn3d_reference(apply3(&r, d)));
            for i in 0..16 {
                let got: f64 = (0..16).map(|j| m[i][j] * y[j]).sum();
                assert!(
                    (got - want[i]).abs() < 1e-12,
                    "({yaw}, {pitch}, {roll}) channel {i}: {got} vs {}",
                    want[i]
                );
            }
        }
    }
}

/// `head_rotation` maps world directions into the head frame: turned 90 degrees left,
/// a source on the world's left is in front. Pitched 90 degrees up, the world's up is
/// in front. Rolled 90 degrees (left ear up), the world's up is toward the left ear.
/// Exact up to the rounding of `sin` / `cos` of `pi / 2`.
#[test]
fn head_rotation_conventions() {
    use thermite_audio::spatial::rotation::head_rotation;
    let q = std::f64::consts::FRAC_PI_2;
    for (r, from, to) in [
        (head_rotation(q, 0.0, 0.0), [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
        (head_rotation(0.0, q, 0.0), [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        (head_rotation(0.0, 0.0, q), [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
    ] {
        let got = apply3(&r, from);
        for i in 0..3 {
            assert!((got[i] - to[i]).abs() < 1e-15, "{from:?} -> {got:?}, want {to:?}");
        }
    }
}

/// `Rotator` against the direct product `M x` per frame: a held matrix applies to
/// every frame. After `set`, the frames of step `s` (16 frames each) use `C + t (T -
/// C)` with `t = (s + 1) / steps`, here from the identity to `T` over 4 steps. 16-term
/// f64 dot products of values below ~4: `1e-12` absolute is far above rounding.
#[test]
fn rotator_holds_and_ramps() {
    use thermite_audio::spatial::rotation::{Rotator, head_rotation, sh_rotation};
    type F = thermite::backend::scalar::f64x16;
    let m = sh_rotation::<f64, 3, 16>(head_rotation(1.1, -0.3, 0.4));
    let frames = 64;
    let x = noise(frames * 16, 90);
    let check = |rot: &mut Rotator<F, 16>, blend: &dyn Fn(usize) -> f64| {
        let mut y = vec![0.0; x.len()];
        rot.process(&x, &mut y);
        for t in 0..frames {
            let b = blend(t);
            for i in 0..16 {
                let want: f64 = (0..16)
                    .map(|j| ((1.0 - b) * f64::from(i == j) + b * m[i][j]) * x[t * 16 + j])
                    .sum();
                assert!(
                    (y[t * 16 + i] - want).abs() < 1e-12,
                    "frame {t} channel {i}: {} vs {want}",
                    y[t * 16 + i]
                );
            }
        }
    };
    let mut rot = Rotator::<F, 16>::new();
    rot.set(m);
    check(&mut rot, &|t| (t / 16 + 1) as f64 / 4.0);
    check(&mut rot, &|_| 1.0);
    let mut held = Rotator::<F, 16>::new();
    held.set(m);
    held.snap();
    check(&mut held, &|_| 1.0);
}

/// `encode_block_ramped` against the direct sum `B[t][c] = sum_g S[t][g] w_t[g][c]`
/// with `w_t = from + (s + 1) / steps (to - from)` for frame `t` in 16-frame step `s`:
/// 40 frames (steps of 16, 16, 8), 3 voices. Sums of 3 products of values below 1 on
/// top of the bus's prior contents: `1e-12` is far above f64 rounding.
#[test]
fn encode_block_ramped_blends_weights_per_step() {
    use thermite_audio::spatial::ambisonics::encode_block_ramped;
    type F = thermite::backend::scalar::f64x16;
    let (g, frames) = (3usize, 40usize);
    let (from, to) = (noise(g * 16, 400), noise(g * 16, 401));
    let src = noise(frames * g, 402);
    let prior = noise(frames * 16, 403);
    let mut bus = prior.clone();
    let mut scratch = vec![0.0; g * 16];
    encode_block_ramped::<F>(&from, &to, &src, &mut bus, &mut scratch);
    for t in 0..frames {
        let s = (t / 16 + 1) as f64 / 3.0;
        for c in 0..16 {
            let want = prior[t * 16 + c]
                + (0..g)
                    .map(|v| src[t * g + v] * (from[v * 16 + c] + s * (to[v * 16 + c] - from[v * 16 + c])))
                    .sum::<f64>();
            assert!(
                (bus[t * 16 + c] - want).abs() < 1e-12,
                "frame {t} channel {c}: {} vs {want}",
                bus[t * 16 + c]
            );
        }
    }
}

// ---- distance ----

mod distance {
    use super::*;
    use thermite::math::policy::DefaultPolicy;
    use thermite_dsp::node::Node;
    use thermite_audio::spatial::distance::*;
    type D4 = thermite::backend::scalar::f64x4;

    fn lanes(v: [f64; 4]) -> D4 {
        D4::from_slice(&v)
    }

    fn get(v: D4) -> [f64; 4] {
        let mut o = [0.0; 4];
        v.copy_to_slice(&mut o);
        o
    }

    /// Each law against its defining formula written out in plain f64 (`powf`, not the
    /// kernel's `exp(ln)`), at distances inside, between and beyond the clamps: `1e-12`
    /// relative covers the policy `exp` / `ln` rounding.
    #[test]
    fn distance_laws_match_definitions() {
        let r = [0.05, 0.7, 3.0, 250.0];
        let laws: [(DistanceLaw<f64>, &dyn Fn(f64) -> f64); 5] = [
            (
                DistanceLaw::SoftInverse {
                    reference: 1.0,
                    soft: 0.2,
                    rolloff: 1.3,
                },
                &|r| (1.0 / (r * r + 0.04)).powf(0.65),
            ),
            (DistanceLaw::InverseClamped { min: 1.0 }, &|r| 1.0 / r.max(1.0)),
            (
                DistanceLaw::InverseRolloff {
                    min: 1.0,
                    max: 100.0,
                    rolloff: 0.5,
                },
                &|r| 1.0 / (1.0 + 0.5 * (r.clamp(1.0, 100.0) - 1.0)),
            ),
            (
                DistanceLaw::Linear {
                    min: 1.0,
                    max: 100.0,
                    rolloff: 1.0,
                },
                &|r| (1.0 - (r.clamp(1.0, 100.0) - 1.0) / 99.0).max(0.0),
            ),
            (
                DistanceLaw::Exponential {
                    min: 1.0,
                    max: 100.0,
                    rolloff: 2.0,
                },
                &|r| (r.clamp(1.0, 100.0)).powf(-2.0),
            ),
        ];
        for (law, want) in laws {
            let got = get(law.gain_p::<D4, DefaultPolicy>(lanes(r)));
            for i in 0..4 {
                let w = want(r[i]);
                assert!(
                    (got[i] - w).abs() <= 1e-12 * w.max(1e-300),
                    "{law:?} at {}: {} vs {w}",
                    r[i],
                    got[i]
                );
            }
        }
    }

    /// Reverb sends. Barron: at `r = c t60 / 3` the propagation time is `t60 / 3`, a
    /// third of a 60 dB decay, so the amplitude send is exactly -20 dB (0.1 x gain).
    /// Power: `gain` at `r = reference`, and `gain / 4` at `2 reference` with exponent 2.
    /// Constant: its gain everywhere.
    #[test]
    fn reverb_send_laws() {
        let (c, t60) = (343.0, 1.5);
        let barron = ReverbSend::Barron {
            gain: 0.8,
            t60,
            speed: c,
        };
        let g = get(barron.gain_p::<D4, DefaultPolicy>(D4::splat(c * t60 / 3.0)));
        assert!((g[0] - 0.08).abs() < 1e-12, "{}", g[0]);
        let power = ReverbSend::Power {
            gain: 0.5,
            reference: 2.0,
            exponent: 2.0,
        };
        let g = get(power.gain_p::<D4, DefaultPolicy>(lanes([2.0, 4.0, 2.0, 4.0])));
        assert!((g[0] - 0.5).abs() < 1e-12 && (g[1] - 0.125).abs() < 1e-12, "{g:?}");
        let g = get(ReverbSend::Constant(0.3).gain_p::<D4, DefaultPolicy>(lanes([0.1, 1.0, 10.0, 100.0])));
        assert_eq!(g, [0.3; 4]);
    }

    /// Sabine: at the critical distance the direct intensity `Q W / (4 pi r^2)` equals
    /// the reverberant `4 W / A`, with `A = 24 ln(10) V / (c t60)`, and `24 ln(10) / 343`
    /// is Sabine's familiar 0.161 (to its three digits).
    #[test]
    fn critical_distance_balances_direct_and_reverberant() {
        let (v, t60, q, c) = (500.0, 1.2, 2.0, 343.0);
        let r = critical_distance(v, t60, q, c);
        let area = 24.0 * std::f64::consts::LN_10 * v / (c * t60);
        let direct = q / (4.0 * std::f64::consts::PI * r * r);
        assert!(
            (direct - 4.0 / area).abs() < 1e-12 * direct,
            "{direct} vs {}",
            4.0 / area
        );
        assert!((24.0 * std::f64::consts::LN_10 / 343.0 - 0.161).abs() < 5e-4);
    }

    /// Dry air at 15 C, 101.325 kPa: the U.S. Standard Atmosphere 1976 tabulates the
    /// sea-level speed of sound as 340.294 m/s (to its last digit, so `1e-3`). Humidity
    /// lowers the mean molar mass, so humid air is faster.
    #[test]
    fn speed_of_sound_standard_atmosphere() {
        let c = speed_of_sound(15.0, 0.0, 101.325);
        assert!((c - 340.294).abs() < 1e-3, "{c}");
        assert!(speed_of_sound(15.0, 95.0, 101.325) > c);
    }

    /// ISO 9613-1 Table 1 at 20 C, 50% RH, 101.325 kPa: 4.66 dB/km at 1 kHz and 29.4
    /// dB/km at "4 kHz", which the standard's note 5 defines as the exact third-octave
    /// frequency `1000 * 10^0.6` = 3981.07 Hz. The table rounds to three digits, so
    /// 0.5%.
    #[test]
    fn iso9613_matches_table() {
        for (f, want) in [(1000.0, 4.66e-3), (1000.0 * 10f64.powf(0.6), 29.4e-3)] {
            let a = iso9613_alpha(f, 20.0, 50.0, 101.325);
            assert!((a - want).abs() < 5e-3 * want, "{f} Hz: {a} vs {want}");
        }
    }

    const AIR_RATE: f64 = 48_000.0;
    const KPA: f64 = 101.325;

    /// `n` log-spaced values from `lo` to `hi`.
    fn geom(lo: f64, hi: f64, n: usize) -> Vec<f64> {
        (0..n).map(|i| lo * (hi / lo).powf(i as f64 / (n - 1) as f64)).collect()
    }

    /// Loss (dB, uncapped) of `n` sections `(b0 + b1 z^-1) / (1 - p z^-1)`, `b1 = 1 - p -
    /// b0`, at `f` Hz, from `|b0 + b1 e^-jw|^2 = b0^2 + b1^2 + 2 b0 b1 cos w` over `|1 - p
    /// e^-jw|^2 = 1 + p^2 - 2 p cos w`.
    fn sections_db(n: usize, c: AirCoefs<f64>, f: f64) -> f64 {
        let cw = (2.0 * std::f64::consts::PI * f / AIR_RATE).cos();
        let b1 = 1.0 - c.p - c.b0;
        let num = c.b0 * c.b0 + b1 * b1 + 2.0 * c.b0 * b1 * cw;
        let den = 1.0 + c.p * c.p - 2.0 * c.p * cw;
        -10.0 * n as f64 * (num / den).log10()
    }

    /// The largest drop in capped loss (dB) between consecutive distances of `dists`, at
    /// any of `freqs`: how much a farther source gets brighter (0 = never).
    fn worst_brightening(
        n: usize,
        coefs: impl Fn(f64) -> AirCoefs<f64>,
        dists: &[f64],
        freqs: &[f64],
    ) -> (f64, f64, f64) {
        let mut worst = (0.0, 0.0, 0.0);
        let mut prev: Vec<f64> = freqs
            .iter()
            .map(|&f| sections_db(n, coefs(dists[0]), f).min(60.0))
            .collect();
        for &d in &dists[1..] {
            let c = coefs(d);
            for (k, &f) in freqs.iter().enumerate() {
                let cur = sections_db(n, c, f).min(60.0);
                if prev[k] - cur > worst.0 {
                    worst = (prev[k] - cur, d, f);
                }
                prev[k] = cur;
            }
        }
        worst
    }

    /// Error of the interpolated table against ISO 9613-1 (`alpha(f) d` dB): both
    /// sides capped at 60 dB (beyond that a source is inaudible either way), over 120 log-spaced frequencies from 125 Hz to 20 kHz,
    /// counting only the "audible" ones where model or ISO is within 30 dB of DC. Returns
    /// per distance `(d, rms, max |error|)`.
    fn iso_errors<const N: usize>(table: &AirTable<N>, temp: f64, rh: f64, dists: &[f64]) -> Vec<(f64, f64, f64)> {
        let freqs = geom(125.0, 20_000.0, 120);
        let alpha: Vec<f64> = freqs.iter().map(|&f| iso9613_alpha(f, temp, rh, KPA)).collect();
        dists
            .iter()
            .map(|&d| {
                let c = table.coefs_scalar(d);
                let (mut sum, mut max, mut count) = (0.0, 0.0f64, 0);
                for (&f, &a) in freqs.iter().zip(&alpha) {
                    let m = sections_db(N, c, f).min(60.0);
                    let t = (a * d).min(60.0);
                    if m.min(t) <= 30.0 {
                        sum += (m - t) * (m - t);
                        max = max.max((m - t).abs());
                        count += 1;
                    }
                }
                (d, (sum / count as f64).sqrt(), max)
            })
            .collect()
    }

    /// The interpolated table against ISO 9613-1 at 241 log-spaced distances from 1 to
    /// 2000 m (mostly between the 64 entries), at 20 C / 50% and 15 C / 95%.
    ///
    /// Bounds come from a denser measurement of this exact design (64-entry lerp of
    /// `(p, b0)`, 601 distances): for N = 3 the worst audible rms / max were
    /// 2.28 / 9.5 dB (20 C 50%) and 2.23 / 7.8 dB (15 C 95%), set by the large-distance
    /// N2-relaxation floor every model of order 3+ shares. Under 0.15 dB rms / 0.8 dB max
    /// out to 50 m. The bounds add roughly 10% (far) and 25% (near) for the different
    /// distance sampling: rms 2.5 / max 10 dB overall, 0.2 / 1.0 dB to 50 m. N = 2
    /// matches N = 3 to about 70 m (0.14 / 0.8 dB at 50 m in that measurement), so the same near
    /// bound. N = 4 has a max of 4.3 dB (study), bounded at 5.
    #[test]
    fn air_table_tracks_iso() {
        let dists = geom(1.0, 2000.0, 241);
        let check = |errs: &[(f64, f64, f64)], far: Option<(f64, f64)>, what: &str| {
            for &(d, rms, max) in errs {
                if d <= 50.0 {
                    assert!(rms <= 0.2 && max <= 1.0, "{what} {d} m: rms {rms} max {max}");
                }
                if let Some((r, m)) = far {
                    assert!(rms <= r && max <= m, "{what} {d} m: rms {rms} max {max}");
                }
            }
        };
        for (temp, rh) in [(20.0, 50.0), (15.0, 95.0)] {
            let table = AirTable::<3>::new(AIR_RATE, temp, rh, KPA);
            check(
                &iso_errors(&table, temp, rh, &dists),
                Some((2.5, 10.0)),
                &format!("N=3 {temp} C {rh}%"),
            );
        }
        let table = AirTable::<2>::new(AIR_RATE, 20.0, 50.0, KPA);
        check(&iso_errors(&table, 20.0, 50.0, &dists), None, "N=2");
        let table = AirTable::<4>::new(AIR_RATE, 20.0, 50.0, KPA);
        check(&iso_errors(&table, 20.0, 50.0, &dists), Some((2.5, 5.0)), "N=4");
    }

    /// The vector lookup equals the scalar one: to `1e-12` for `f64` lanes (policy `ln`
    /// and the lerp, a few ulps of the coefficients) and `1e-5` for `f32` lanes (the
    /// `f32` copy of the table, ~6e-8, plus `f32` `ln r` error of ~1e-6 in the entry
    /// position, times a per-entry coefficient change well under 1). Distances cover
    /// below, inside and beyond the table.
    #[test]
    fn air_table_vector_lookup() {
        type F8 = thermite::backend::scalar::f32x8;
        let table = AirTable::<3>::new(AIR_RATE, 20.0, 50.0, KPA);
        let rs = [0.1f32, 0.5, 3.0, 17.0, 90.0, 400.0, 1500.0, 5000.0];
        let c = table.coefs_p::<F8, DefaultPolicy>(F8::from_slice(&rs));
        let (mut p, mut b0) = ([0.0f32; 8], [0.0f32; 8]);
        c.p.copy_to_slice(&mut p);
        c.b0.copy_to_slice(&mut b0);
        for i in 0..8 {
            let want = table.coefs_scalar(rs[i] as f64);
            assert!(
                (p[i] as f64 - want.p).abs() < 1e-5 && (b0[i] as f64 - want.b0).abs() < 1e-5,
                "r {}: {:?} vs {want:?}",
                rs[i],
                (p[i], b0[i])
            );
        }
        let rs = [0.3, 42.0, 91.7, 1999.0];
        let c = table.coefs_p::<D4, DefaultPolicy>(lanes(rs));
        let (p, b0) = (get(c.p), get(c.b0));
        for i in 0..4 {
            let want = table.coefs_scalar(rs[i]);
            assert!(
                (p[i] - want.p).abs() < 1e-12 && (b0[i] - want.b0).abs() < 1e-12,
                "r {}: {:?} vs {want:?}",
                rs[i],
                (p[i], b0[i])
            );
        }
    }

    /// The air filter's frequency response (`[c; 3]` as a cascade of `AirCoefs`) against
    /// the closed-form loss of `air_loss`: `-20 log10 |H| = loss` dB, one distance per
    /// lane. `1e-9` dB allows rounding only.
    #[test]
    fn air_frequency_response_matches_loss() {
        use thermite_dsp::filter::FrequencyResponse;
        let table = AirTable::<3>::new(AIR_RATE, 20.0, 50.0, KPA);
        let rs = [0.5, 30.0, 300.0, 1500.0];
        let c = table.coefs_p::<D4, DefaultPolicy>(lanes(rs));
        let (p, b0) = (get(c.p), get(c.b0));
        for w in [0.01, 0.3, 1.0, 2.0, 3.0] {
            let h = [c; 3].response(D4::splat(w));
            let (re, im) = (get(h.re), get(h.im));
            for i in 0..4 {
                let got = -10.0 * (re[i] * re[i] + im[i] * im[i]).log10();
                let want = air_loss(3, AirCoefs { p: p[i], b0: b0[i] }, w);
                assert!((got - want).abs() < 1e-9, "r {} w {w}: {got} vs {want} dB", rs[i]);
            }
        }
    }

    /// Scalar `AirCoefs<f64>` storage evaluates the same response as the same values in
    /// vector storage (bitwise: the same per-lane arithmetic after the broadcast). Promoted
    /// to `Dual` storage, a section built from them runs with the plain section's value
    /// exactly and, with the input's derivative set to a second signal `u`, the section's
    /// response to `u` (it is linear), against a central difference of plain runs.
    #[test]
    fn air_coefs_scalar_vector_and_promoted_storage() {
        use thermite::into_vector::Promote;
        use thermite_dsp::filter::{FirstOrder, FirstOrderCoefs, FrequencyResponse};
        use thermite_dual::Dual;
        type D = Dual<D4, 1>;
        let table = AirTable::<3>::new(AIR_RATE, 20.0, 50.0, KPA);
        let sig = |seed: u64| -> Vec<D4> {
            let mut st = seed;
            (0..400)
                .map(|_| {
                    let mut l = [0.0; 4];
                    for v in &mut l {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        *v = (st >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                    }
                    D4::from_slice(&l)
                })
                .collect()
        };
        let (x, u) = (sig(3), sig(4));
        for r in [0.5, 30.0, 300.0, 1500.0] {
            let s = table.coefs_scalar(r);
            let v = AirCoefs::<D4> {
                p: D4::splat(s.p),
                b0: D4::splat(s.b0),
            };
            for w in [0.01, 0.3, 1.0, 2.0, 3.0] {
                let hs = FrequencyResponse::<D4>::response(&[s; 3], D4::splat(w));
                let hv = [v; 3].response(D4::splat(w));
                for l in 0..4 {
                    let ok = hs.re.extractv(l).to_bits() == hv.re.extractv(l).to_bits()
                        && hs.im.extractv(l).to_bits() == hv.im.extractv(l).to_bits();
                    assert!(ok, "r {r} w {w} lane {l}: scalar vs vector storage");
                }
            }

            let d: AirCoefs<D> = Promote::<D4>::promote::<D>(&s);
            let mut dual = FirstOrder::<D>::new(FirstOrderCoefs::new(d.b0, d.b1(), d.p));
            let h = 1e-3;
            let run = |e: f64| -> Vec<D4> {
                let mut f = FirstOrder::<D4>::new(FirstOrderCoefs::new(v.b0, v.b1(), v.p));
                x.iter().zip(&u).map(|(&x, &u)| f.tick(D4::splat(e).mul_adde(u, x))).collect()
            };
            let (at, hi, lo) = (run(0.0), run(h), run(-h));
            let scale = hi.iter().chain(&lo).fold(0.0f64, |m, y| (0..4).fold(m, |m, l| m.max(y.extractv(l).abs())));
            for n in 0..x.len() {
                let y = dual.tick(D { re: x[n], dual: [u[n]] });
                for l in 0..4 {
                    assert!(y.re.extractv(l).to_bits() == at[n].extractv(l).to_bits(), "r {r} sample {n}: promoted value");
                    let want = (hi[n].extractv(l) - lo[n].extractv(l)) / (2.0 * h);
                    // Linear in the input: no truncation error, only each run's rounding
                    // (~1e-16 of `scale`) over 2h.
                    assert!((y.dual[0].extractv(l) - want).abs() <= 1e-12 * scale / h, "r {r} sample {n}: derivative");
                }
            }
        }
    }

    /// A farther source is never brighter: along 1201 log-spaced distances over the
    /// whole table (0.25-2000 m, about 19 per interval), the interpolated cascade's loss,
    /// capped at 60 dB, never drops at any of 300 log-spaced frequencies from 20 Hz to
    /// 21.6 kHz (denser than and beyond the fit grid). The loss is computed from the
    /// closed-form response. `1e-9` dB allows rounding only.
    #[test]
    fn air_table_darkens_with_distance() {
        let dists = geom(AirTable::<3>::MIN_DISTANCE, AirTable::<3>::MAX_DISTANCE, 1201);
        let freqs = geom(20.0, 21_600.0, 300);
        let t3 = AirTable::<3>::new(AIR_RATE, 20.0, 50.0, KPA);
        let t3w = AirTable::<3>::new(AIR_RATE, 15.0, 95.0, KPA);
        let t2 = AirTable::<2>::new(AIR_RATE, 20.0, 50.0, KPA);
        let t4 = AirTable::<4>::new(AIR_RATE, 20.0, 50.0, KPA);
        type Lookup<'a> = &'a dyn Fn(f64) -> AirCoefs<f64>;
        let cases: [(&str, usize, Lookup); 4] = [
            ("N=3 20/50", 3, &|d| t3.coefs_scalar(d)),
            ("N=3 15/95", 3, &|d| t3w.coefs_scalar(d)),
            ("N=2 20/50", 2, &|d| t2.coefs_scalar(d)),
            ("N=4 20/50", 4, &|d| t4.coefs_scalar(d)),
        ];
        for (what, n, coefs) in cases {
            let w = worst_brightening(n, coefs, &dists, &freqs);
            assert!(w.0 <= 1e-9, "{what}: brighter by {} dB at {} m, {} Hz", w.0, w.1, w.2);
        }
    }

    /// Weather crossfades: entry-wise blends of two tables (20 C 50% with 15 C 95%, and
    /// with 0 C 50%, the largest change of response shape among the weathers tried) still darken monotonically along
    /// distance at every blend weight tried, by the same dense check as
    /// `air_table_darkens_with_distance`, and the blend's ends are the tables exactly
    /// (`(1 - t) a + t b` at `t = 0, 1`).
    #[test]
    fn air_table_blend_darkens() {
        let dists = geom(AirTable::<3>::MIN_DISTANCE, AirTable::<3>::MAX_DISTANCE, 1201);
        let freqs = geom(20.0, 21_600.0, 300);
        let a = AirTable::<3>::new(AIR_RATE, 20.0, 50.0, KPA);
        for (temp, rh) in [(15.0, 95.0), (0.0, 50.0)] {
            let b = AirTable::<3>::new(AIR_RATE, temp, rh, KPA);
            let mut mix = a.clone();
            for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
                mix.blend_from(&a, &b, t);
                let w = worst_brightening(3, |d| mix.coefs_scalar(d), &dists, &freqs);
                assert!(
                    w.0 <= 1e-9,
                    "blend to {temp}/{rh} t {t}: brighter by {} dB at {} m, {} Hz",
                    w.0,
                    w.1,
                    w.2
                );
            }
            for i in 0..AirTable::<3>::ENTRIES {
                assert_eq!(AirTable::blend(&a, &b, 0.0).entry(i), a.entry(i));
                assert_eq!(AirTable::blend(&a, &b, 1.0).entry(i), b.entry(i));
            }
        }
    }

    /// The fit's objective, written out from `AirTable`'s and `air_fit`'s docs: the sum
    /// over 140 log-spaced frequencies from 40 Hz to 20 kHz of `(w (min(L, 60) - t))^2`,
    /// `t = min(alpha d, 60)`, `w = 1 / (1 + t / 15)`, for `n` sections with pole `p`
    /// and zero `q`.
    fn fit_cost(n: usize, p: f64, q: f64, d: f64, alpha: &[(f64, f64)]) -> f64 {
        let c = AirCoefs {
            p,
            b0: (1.0 - p) / (1.0 - q),
        };
        alpha
            .iter()
            .map(|&(f, a)| {
                let t = (a * d).min(60.0);
                ((sections_db(n, c, f).min(60.0) - t) / (1.0 + t / 15.0)).powi(2)
            })
            .sum()
    }

    /// Golden-section minimum of `cost` over `[lo, hi]` (the search the shipped one-pole
    /// table used), 100 steps.
    fn golden(cost: impl Fn(f64) -> f64, lo: f64, hi: f64) -> f64 {
        let g = (5f64.sqrt() - 1.0) / 2.0;
        let (mut a, mut b) = (lo, hi);
        for _ in 0..100 {
            let (c, d) = (b - g * (b - a), a + g * (b - a));
            if cost(c) < cost(d) {
                b = d;
            } else {
                a = c;
            }
        }
        cost(0.5 * (a + b))
    }

    /// Each table entry is a constrained stationary point of the fit objective
    /// (`fit_cost`, recomputed here), and no worse than the golden-section shared-pole
    /// fits at that distance. For N = 3 at 20 C 50% and 15 C 95%, and N = 2, 4 at 20 C
    /// 50%. (A stationary entry also shows the never-brighter guard did not replace it.)
    ///
    /// Stationarity: LM stops once a step lowers the cost `C` by at most `1e-14 (1 + C)`.
    /// With `C = sum r^2`, gradient `2 J^T r` and Hessian ~`2 J^T J`, a Gauss-Newton step
    /// lowers `C` by `g^T A^-1 g >= g_i^2 / A_ii` (`g = J^T r`, `A = J^T J`, Cauchy-
    /// Schwarz), so at the stop `|dC/dx_i| <= sqrt(2 H_ii 1e-14 (1 + C))` ~
    /// `1.4e-7 sqrt(H_ii (1 + C))`. The test allows `1e-5 sqrt(H_ii (1 + C))` for damped
    /// final steps and the central differences (`h = 1e-6` for the gradient, `1e-4` for
    /// `H_ii`). An entry with `q` on its bound `-1` (zero at Nyquist) must only not
    /// improve inward: `dC/dq >= -tol` one-sided.
    ///
    /// Comparisons (same objective, `1e-9` relative slack for rounding): the shared-pole
    /// fits nested in this model, `q = 0` (`N` one-poles sharing a pole, the shipped
    /// structure) and `q = -1` (`N` bilinear one-poles), and the shipped design itself,
    /// two one-poles sharing a pole, each by golden-section search over `p` in `[0,
    /// 0.9999]`.
    #[test]
    fn air_fit_stationary_and_beats_golden_section() {
        air_fit_check::<3>(20.0, 50.0);
        air_fit_check::<3>(15.0, 95.0);
        air_fit_check::<2>(20.0, 50.0);
        air_fit_check::<4>(20.0, 50.0);
    }

    fn air_fit_check<const N: usize>(temp: f64, rh: f64) {
        let freqs = geom(40.0, 20_000.0, 140);
        let alpha: Vec<(f64, f64)> = freqs.iter().map(|&f| (f, iso9613_alpha(f, temp, rh, KPA))).collect();
        let table = AirTable::<N>::new(AIR_RATE, temp, rh, KPA);
        let n = N;
        for i in 0..AirTable::<N>::ENTRIES {
            let d = AirTable::<N>::entry_distance(i);
            let e = table.entry(i);
            let (p, q) = (e.p, e.zero());
            let cost = |p: f64, q: f64| fit_cost(n, p, q, d, &alpha);
            let c0 = cost(p, q);
            let (h, h2) = (1e-6, 1e-4);
            let gp = (cost(p + h, q) - cost(p - h, q)) / (2.0 * h);
            let hp = (cost(p + h2, q) - 2.0 * c0 + cost(p - h2, q)) / (h2 * h2);
            let tol_p = 1e-5 * (hp.abs() * (1.0 + c0)).sqrt();
            assert!(
                gp.abs() <= tol_p,
                "N={N} {temp}/{rh} {d} m:dC/dp {gp} > {tol_p} at ({p}, {q})"
            );
            if q <= -1.0 + 1e-12 {
                let gq = (cost(p, -1.0 + h) - c0) / h;
                let hq = (cost(p, -1.0 + 2.0 * h2) - 2.0 * cost(p, -1.0 + h2) + c0) / (h2 * h2);
                let tol_q = 1e-5 * (hq.abs() * (1.0 + c0)).sqrt();
                assert!(
                    gq >= -tol_q,
                    "N={N} {temp}/{rh} {d} m:bound q = -1 not optimal, dC/dq {gq}"
                );
            } else {
                let gq = (cost(p, q + h) - cost(p, q - h)) / (2.0 * h);
                let hq = (cost(p, q + h2) - 2.0 * c0 + cost(p, q - h2)) / (h2 * h2);
                let tol_q = 1e-5 * (hq.abs() * (1.0 + c0)).sqrt();
                assert!(
                    gq.abs() <= tol_q,
                    "N={N} {temp}/{rh} {d} m:dC/dq {gq} > {tol_q} at ({p}, {q})"
                );
            }
            let slack = |c: f64| c * (1.0 + 1e-9) + 1e-15;
            let one_poles = golden(|p| cost(p, 0.0), 0.0, 0.9999);
            let bilinear = golden(|p| cost(p, -1.0), 0.0, 0.9999);
            let shipped = golden(|p| fit_cost(2, p, 0.0, d, &alpha), 0.0, 0.9999);
            assert!(
                c0 <= slack(one_poles),
                "N={N} {temp}/{rh} {d} m:{c0} > q = 0 slice {one_poles}"
            );
            assert!(
                c0 <= slack(bilinear),
                "N={N} {temp}/{rh} {d} m:{c0} > q = -1 slice {bilinear}"
            );
            assert!(
                c0 <= slack(shipped),
                "N={N} {temp}/{rh} {d} m:{c0} > shipped two one-poles {shipped}"
            );
        }
    }

    /// The node against the defining recursion in plain `f64`: per section `y = b0 x + b1
    /// x[-1] + p y[-1]`, `b1 = 1 - p - b0`, sections in series, with `(p, b0)` ramped
    /// linearly per sample (sample `k` of an `n`-frame ramp uses `c0 + (k / n)(c1 - c0)`,
    /// the target exactly at `k = n`). Four lanes ramp between different table distances
    /// over blocks of 64, 37 and 1 frames, plus a block at rest. `1e-12` covers the
    /// node's incremental ramp (`k` rounding steps of ~1e-16) through a contracting
    /// filter.
    fn air_node_matches_recursion<const N: usize>() {
        let table = AirTable::<N>::new(AIR_RATE, 20.0, 50.0, KPA);
        let stops = [
            [2.0, 30.0, 150.0, 1500.0],
            [5.0, 90.0, 600.0, 2000.0],
            [0.5, 60.0, 95.0, 300.0],
            [1.0, 1.0, 2000.0, 0.25],
        ];
        let blocks = [64usize, 37, 1, 50];
        let x = noise(blocks.iter().sum(), 77);
        let start: Vec<AirCoefs<f64>> = stops[0].iter().map(|&d| table.coefs_scalar(d)).collect();
        let mut node = AirFilter::<D4, N>::new(AirCoefs {
            p: lanes([start[0].p, start[1].p, start[2].p, start[3].p]),
            b0: lanes([start[0].b0, start[1].b0, start[2].b0, start[3].b0]),
        });
        let mut cur = start.clone();
        let mut state = [[0.0f64; 5]; 4];
        let mut t = 0;
        for (b, &frames) in blocks.iter().enumerate() {
            let to: Vec<AirCoefs<f64>> = stops[(b + 1) % 4].iter().map(|&d| table.coefs_scalar(d)).collect();
            let ramped = b < 3;
            if ramped {
                node.ramp(
                    AirCoefs {
                        p: lanes([to[0].p, to[1].p, to[2].p, to[3].p]),
                        b0: lanes([to[0].b0, to[1].b0, to[2].b0, to[3].b0]),
                    },
                    frames,
                );
            }
            for k in 1..=frames {
                let y = get(node.tick(D4::splat(x[t])));
                for l in 0..4 {
                    let c = if ramped {
                        AirCoefs::lerp(cur[l], to[l], k as f64 / frames as f64)
                    } else {
                        cur[l]
                    };
                    let (p, b0, b1) = (c.p, c.b0, 1.0 - c.p - c.b0);
                    // state[l] = [x[-1], y_1[-1], .., y_N[-1]]
                    let mut v = x[t];
                    for s in 0..N {
                        let out = b0 * v + b1 * state[l][s] + p * state[l][s + 1];
                        state[l][s] = v;
                        v = out;
                    }
                    state[l][N] = v;
                    assert!(
                        (y[l] - v).abs() <= 1e-12,
                        "N {N} block {b} frame {k} lane {l}: {} vs {v}",
                        y[l]
                    );
                }
                t += 1;
            }
            if ramped {
                cur = to;
            }
        }
    }

    #[test]
    fn air_node_matches_recursion_all_orders() {
        air_node_matches_recursion::<2>();
        air_node_matches_recursion::<3>();
        air_node_matches_recursion::<4>();
    }

    /// Unity DC holds exactly through ramps: with every state at 1 (reached in `N + 1`
    /// samples of a constant 1 through the bypass section) and `b0 + b1 + p = 1`, each
    /// section outputs `b0 + b1 + p = 1`. The ramps move `b1` with `p` and `b0`, so the
    /// sum stays 1 up to rounding (`1e-12`, accumulated over the ramp's adds).
    ///
    /// Stability under ramps: a section with `|p| <= P` and `|b0| + |b1| <= B` along the
    /// ramp (both convex in the coefficients, so maxima of the ends) driven by `|x| <=
    /// 1` from rest keeps `|y| <= B / (1 - P)`; the cascade's bound is that to the `N`.
    /// Ramps between extreme sections (`p` from -0.95 to 0.995, `b0` from -0.5 to 2) on
    /// noise stay within it.
    #[test]
    fn air_node_unity_dc_and_stable_under_ramps() {
        let table = AirTable::<3>::new(AIR_RATE, 20.0, 50.0, KPA);
        let mut f = AirFilter::<D4, 3>::default();
        for _ in 0..4 {
            f.tick(D4::ONE);
        }
        for (k, ds) in [
            [1.0, 50.0, 300.0, 2000.0],
            [2000.0, 0.25, 92.0, 10.0],
            [7.0, 700.0, 70.0, 0.7],
        ]
        .iter()
        .enumerate()
        {
            let c: Vec<AirCoefs<f64>> = ds.iter().map(|&d| table.coefs_scalar(d)).collect();
            f.ramp(
                AirCoefs {
                    p: lanes([c[0].p, c[1].p, c[2].p, c[3].p]),
                    b0: lanes([c[0].b0, c[1].b0, c[2].b0, c[3].b0]),
                },
                100 + 17 * k,
            );
            for _ in 0..200 {
                let y = get(f.tick(D4::ONE));
                for v in y {
                    assert!((v - 1.0).abs() <= 1e-12, "DC gain {v}");
                }
            }
        }
        let ends = [
            AirCoefs { p: -0.95, b0: -0.5 },
            AirCoefs { p: 0.995, b0: 2.0 },
            AirCoefs { p: 0.5, b0: 0.01 },
            AirCoefs { p: 0.995, b0: -0.5 },
        ];
        let x = noise(4 * 256, 5);
        let mut f = AirFilter::<D4, 3>::default();
        f.ramp(
            AirCoefs {
                p: lanes([ends[0].p, ends[1].p, ends[2].p, ends[3].p]),
                b0: lanes([ends[0].b0, ends[1].b0, ends[2].b0, ends[3].b0]),
            },
            0,
        );
        // Per lane, the largest |p| and |b0| + |b1| seen so far.
        let sec = |c: AirCoefs<f64>| (c.p.abs(), c.b0.abs() + (1.0 - c.p - c.b0).abs());
        let mut seen: Vec<(f64, f64)> = ends.iter().map(|&c| sec(c)).collect();
        for (b, xs) in x.chunks(256).enumerate() {
            let to = [ends[(b + 1) % 4], ends[(b + 2) % 4], ends[(b + 3) % 4], ends[b % 4]];
            f.ramp(
                AirCoefs {
                    p: lanes([to[0].p, to[1].p, to[2].p, to[3].p]),
                    b0: lanes([to[0].b0, to[1].b0, to[2].b0, to[3].b0]),
                },
                256,
            );
            for l in 0..4 {
                let (p, s) = sec(to[l]);
                seen[l] = (seen[l].0.max(p), seen[l].1.max(s));
            }
            for &v in xs {
                let y = get(f.tick(D4::splat(v)));
                for l in 0..4 {
                    let bound = (seen[l].1 / (1.0 - seen[l].0)).powi(3);
                    assert!(
                        y[l].is_finite() && y[l].abs() <= bound * (1.0 + 1e-12),
                        "lane {l}: |{}| > {bound}",
                        y[l]
                    );
                }
            }
        }
    }

    /// `TriBand`: equal gains give back the input (the bands sum to it). Gains (1, 0, 0)
    /// leave the low band, the one-pole `LP_a` with impulse response `(1 - a) a^n`, `a =
    /// exp(-2 pi f_low / rate)`.
    #[test]
    fn triband_reconstructs_and_splits() {
        let rate = 48_000.0;
        let x = noise(64, 600);
        let mut eq = TriBand::<D4>::new(rate, 800.0, 8000.0);
        eq.ramp([D4::splat(0.7); 3], 0);
        for &v in &x {
            let y = get(eq.tick(D4::splat(v)));
            assert!((y[0] - 0.7 * v).abs() < 1e-12, "{} vs {}", y[0], 0.7 * v);
        }
        let mut eq = TriBand::<D4>::new(rate, 800.0, 8000.0);
        eq.ramp([D4::ONE, D4::ZERO, D4::ZERO], 0);
        let a = (-2.0 * std::f64::consts::PI * 800.0 / rate).exp();
        for n in 0..32 {
            let y = get(eq.tick(if n == 0 { D4::ONE } else { D4::ZERO }));
            let want = (1.0 - a) * a.powi(n);
            assert!((y[0] - want).abs() < 1e-12, "n {n}: {} vs {want}", y[0]);
        }
    }

    /// Cardioid (`w = 1/2`, `p = 1`): 1 on axis, 1/2 at 90 degrees, 0 behind. `p = 2`
    /// squares it.
    #[test]
    fn directivity_patterns() {
        let cos = lanes([1.0, 0.0, -1.0, 0.5]);
        let g = get(directivity_p::<D4, DefaultPolicy>(cos, 0.5, 1.0));
        let want = [1.0, 0.5, 0.0, 0.75];
        let g2 = get(directivity_p::<D4, DefaultPolicy>(cos, 0.5, 2.0));
        for i in 0..4 {
            assert!((g[i] - want[i]).abs() < 1e-12, "{g:?}");
            assert!((g2[i] - want[i] * want[i]).abs() < 1e-12, "{g2:?}");
        }
    }

    /// `cap_gains` against the Funk-Hecke integral `int_x^1 P_l(t) dt / (1 - x)`
    /// evaluated by composite Simpson (2000 panels, the integrand is a cubic or lower
    /// polynomial, so Simpson is exact up to rounding) with the Legendre polynomials
    /// written out, at caps of 60, 120 and 180 degrees and a point. With energy
    /// normalization `sum_l (2l + 1) g_l^2 = 16` (order 3).
    #[test]
    fn cap_gains_match_funk_hecke() {
        let legendre = |l: usize, t: f64| match l {
            0 => 1.0,
            1 => t,
            2 => 0.5 * (3.0 * t * t - 1.0),
            _ => 0.5 * (5.0 * t * t * t - 3.0 * t),
        };
        let xs = [60f64.to_radians().cos(), 120f64.to_radians().cos(), -1.0, 1.0];
        let g = cap_gains::<D4, 3, 16>(lanes(xs), false);
        for (i, &x) in xs.iter().enumerate() {
            for l in 0..4 {
                let want = if x == 1.0 {
                    1.0
                } else {
                    let n = 2000;
                    let h = (1.0 - x) / n as f64;
                    let mut s = legendre(l, x) + legendre(l, 1.0);
                    for k in 1..n {
                        s += if k % 2 == 1 { 4.0 } else { 2.0 } * legendre(l, x + k as f64 * h);
                    }
                    s * h / 3.0 / (1.0 - x)
                };
                let got = get(g[l])[i];
                assert!((got - want).abs() < 1e-12, "x {x} l {l}: {got} vs {want}");
            }
        }
        let e = cap_gains::<D4, 3, 16>(lanes(xs), true);
        for i in 0..4 {
            let s: f64 = (0..4).map(|l| (2 * l + 1) as f64 * get(e[l])[i].powi(2)).sum();
            assert!((s - 16.0).abs() < 1e-12, "lane {i}: {s}");
        }
    }

    /// `inside_cap`: `2 r / r_in - 1` clamped, so a point (1) at and beyond `r_in`, the
    /// whole sphere (-1) at the centre, half the sphere (0) half-way. A wider own cap
    /// wins. At the centre `cap_gains` keeps degree 0 only.
    #[test]
    fn inside_cap_spreads_to_the_whole_sphere() {
        use thermite_audio::spatial::distance::inside_cap;
        let point = lanes([1.0; 4]);
        // Binary-exact distances, so the expected cosines are exact.
        let x = inside_cap(lanes([0.0, 0.0625, 0.125, 0.3]), 0.125, point);
        assert_eq!(get(x), [-1.0, 0.0, 1.0, 1.0]);
        let x = inside_cap(lanes([0.09375, 0.09375, 0.5, 0.0]), 0.125, lanes([0.9, 0.0, -0.2, 1.0]));
        assert_eq!(get(x), [0.5, 0.0, -0.2, -1.0]);
        let g = cap_gains::<D4, 3, 16>(inside_cap(lanes([0.0; 4]), 0.125, point), false);
        assert_eq!(get(g[0]), [1.0; 4]);
        for l in 1..4 {
            assert!(get(g[l]).iter().all(|v| v.abs() < 1e-15), "degree {l}: {:?}", get(g[l]));
        }
    }

    /// `encode_scaled` is `encode` with every channel of degree `l` times `gains[l]`.
    #[test]
    fn encode_scaled_scales_by_degree() {
        let enc = Encoder::<D4, 3, 16>::new();
        let d = normalize([0.3, -0.5, 0.8]);
        let (x, y, z) = (D4::splat(d[0]), D4::splat(d[1]), D4::splat(d[2]));
        let mut plain = [0.0; 64];
        enc.encode(x, y, z, &mut plain);
        let mut gains = [D4::ZERO; 16];
        for (l, g) in [0.9, 0.6, 0.3, 0.1].iter().enumerate() {
            gains[l] = D4::splat(*g);
        }
        let mut scaled = [0.0; 64];
        enc.encode_scaled(x, y, z, &gains, &mut scaled);
        for c in 0..64 {
            let l = ((c % 16) as f64).sqrt() as usize;
            assert_eq!(scaled[c], plain[c] * [0.9, 0.6, 0.3, 0.1][l], "channel {c}");
        }
    }
}

// ---- propagation ----

mod propagation {
    use thermite::prelude::*;
    use thermite_dsp::node::{Node, Owned};
    use thermite_audio::spatial::distance::{delay_samples, speed_of_sound};
    use thermite_audio::spatial::propagation::{
        DopplerMode, DopplerScale, Propagation, doppler_ratio, doppler_ratio_scaled,
    };
    type D4 = thermite::backend::scalar::f64x4;

    /// `Uniform { scale }` maps every delay to exactly `scale D` (multiplying by a splat
    /// is one rounding of the true product, and the test values are exact in f64), in
    /// lanes and as a scalar. `doppler_ratio_scaled` at scale 1 is `doppler_ratio`, and at
    /// scale 2 is `c / (c + 2 v)` by its definition.
    #[test]
    fn doppler_scale_uniform() {
        let s = DopplerScale::new(DopplerMode::Uniform { scale: 2.5 });
        for d in [0.0, 1.0, 140.0, 41_984.0] {
            assert_eq!(get(s.delay(D4::splat(d)))[0], 2.5 * d);
            assert_eq!(s.delay_scalar(d), 2.5 * d);
        }
        assert_eq!(s.max_delay(100.0), 250.0);
        let (v, c) = (lanes([-30.0, -5.0, 5.0, 30.0]), 343.0);
        assert_eq!(get(doppler_ratio_scaled(v, c, 1.0)), get(doppler_ratio(v, c)));
        for (got, vi) in get(doppler_ratio_scaled(v, c, 2.0)).iter().zip(get(v)) {
            assert!((got - c / (c + 2.0 * vi)).abs() < 1e-15, "{got}");
        }
    }

    /// `Near { scale k, radius R }` is `D' = D + (k - 1) R tanh(D / R)`, checked against
    /// that formula in f64 (tolerance: the vector tanh's error, well under 1e-12 of R).
    /// Its defining properties: `D' (0) = 0` (a source at the listener has no delay),
    /// local slope (pitch exaggeration, by a central difference of width `h`) `1 + (k -
    /// 1) / cosh^2(D / R)`, which is `k` at the listener and within 1e-3 of 1 by `D = 5
    /// R` (`1 / cosh^2(5) = 1.8e-4`); the time-of-flight error `D' - D` stays below `(k -
    /// 1) R`, and the warp is monotonic (a source moving away is always heard later).
    #[test]
    fn doppler_scale_near() {
        let (k, r) = (2.0, 1400.0);
        let s = DopplerScale::new(DopplerMode::Near { scale: k, radius: r });
        let want = |d: f64| d + (k - 1.0) * r * (d / r).tanh();
        let ds = [0.0, 10.0, 700.0, 1400.0, 2800.0, 7000.0, 42_000.0];
        let got = get(s.delay(lanes([ds[0], ds[1], ds[2], ds[3]])));
        for (g, d) in got.iter().zip(&ds) {
            assert!(
                (g - want(*d)).abs() < 1e-12 * r.max(*d),
                "lane {d}: {g} vs {}",
                want(*d)
            );
        }
        for &d in &ds {
            assert!((s.delay_scalar(d) - want(d)).abs() < 1e-12 * r.max(d), "scalar {d}");
            assert!(s.delay_scalar(d) - d <= (k - 1.0) * r + 1e-9, "latency error at {d}");
        }
        assert_eq!(s.delay_scalar(0.0), 0.0);
        // The metre form is the same mode with radius `metres rate / c`.
        assert_eq!(
            DopplerScale::near(k, 10.0, 48_000.0, 343.0),
            DopplerScale::new(DopplerMode::Near {
                scale: k,
                radius: 10.0 * 48_000.0 / 343.0
            })
        );
        assert_eq!(DopplerScale::<f64>::physical(), DopplerScale::uniform(1.0));
        let h = 1e-3;
        let slope = |d: f64| (s.delay_scalar(d + h) - s.delay_scalar(d - h)) / (2.0 * h);
        assert!((slope(h) - k).abs() < 1e-6, "slope at the listener {}", slope(h));
        for &d in &[700.0, 1400.0, 2800.0] {
            let w = 1.0 + (k - 1.0) / (d / r).cosh().powi(2);
            assert!((slope(d) - w).abs() < 1e-6, "slope at {d}: {} vs {w}", slope(d));
        }
        assert!((slope(5.0 * r) - 1.0).abs() < 1e-3, "far slope {}", slope(5.0 * r));
        let mut prev = -1.0;
        for i in 0..2000 {
            let d = s.delay_scalar(i as f64 * 25.0);
            assert!(d > prev, "monotonic at {i}");
            prev = d;
        }
    }

    fn lanes(v: [f64; 4]) -> D4 {
        D4::from_slice(&v)
    }

    fn get(v: D4) -> [f64; 4] {
        let mut o = [0.0; 4];
        v.copy_to_slice(&mut o);
        o
    }

    /// The Catmull-Rom kernel: the response at read position `u` (samples from the
    /// written sample) of the cubic used by the delay line. With the spline's `y1 = 1`
    /// and the other points 0, `spline` is `1 - 5/2 t^2 + 3/2 t^3`. With `y0 = 1` or
    /// `y2 = 1` it is the outer piece.
    fn catmull_rom(u: f64) -> f64 {
        let a = u.abs();
        if a <= 1.0 {
            1.5 * a * a * a - 2.5 * a * a + 1.0
        } else if a < 2.0 {
            -0.5 * a * a * a + 2.5 * a * a - 4.0 * a + 2.0
        } else {
            0.0
        }
    }

    /// Error bound of the cubic read for a signal with `|f'''| <= m`. It reproduces
    /// quadratics, so with `q` the quadratic Taylor polynomial at the read point `t` in
    /// `[0, 1]` the error is `sum_k w_k(t) R(k)`, `|R(k)| <= m |k - t|^3 / 6`, over points
    /// `k = -1, 0, 1, 2`. Weights: `|w_-1|, |w_2| <= 2/27` (`t (1 - t)^2 / 2` and
    /// `t^2 (1 - t) / 2`), `|w_0|, |w_1| <= 1`, with `|k - t|^3 <= 8, 1, 1, 8`, so the
    /// error is at most `(2 + 32/27) m / 6`.
    pub(super) fn cubic_bound(m: f64) -> f64 {
        (2.0 + 32.0 / 27.0) * m / 6.0
    }

    /// A static source: an impulse comes out as the cubic kernel centred on `D = r fs / c`
    /// (`speed_of_sound` at 20 C, 50 %), i.e. `y[n] = K(n - D)` exactly, peaking at
    /// `round(D)` since `K` falls with `|u|` on `[0, 1]` and stays under `2/27` beyond.
    #[test]
    fn time_of_flight_is_r_over_c() {
        let fs = 48_000.0;
        let c = speed_of_sound(20.0, 50.0, 101.325);
        let r = lanes([1.3, 10.0, 37.7, 120.0]);
        let d = get(delay_samples(r, fs, c));
        let mut line = Owned::new(Propagation::<D4>::new(20_000, 0.5, 1000.0));
        line.parts().0.snap(lanes(d));
        let mut peak = [(0usize, 0.0f64); 4];
        for n in 0..18_000 {
            let x = if n == 0 { D4::ONE } else { D4::ZERO };
            let y = get(line.tick(x));
            for k in 0..4 {
                let want = catmull_rom(n as f64 - d[k]);
                assert!((y[k] - want).abs() < 1e-12, "lane {k} n {n}: {} vs {want}", y[k]);
                if y[k] > peak[k].1 {
                    peak[k] = (n, y[k]);
                }
            }
        }
        for k in 0..4 {
            assert_eq!(peak[k].0, d[k].round() as usize, "lane {k}: D = {}", d[k]);
        }
    }

    /// Constant range rate: targets `D0 + s B (b + 1)` per block `b` ramp the delay so
    /// sample `n` reads at `D_n = D0 + s (n + 1)`, and a sine `sin(w n)` comes out as
    /// `sin(w (n - D_n)) = sin(w (1 - s) n - w (D0 + s))`: frequency ratio `1 - s`, the
    /// classical moving-source Doppler `c / (c + v)` to first order in `s = v / c`. Within
    /// the cubic's error for `|f'''| <= w^3` ([`cubic_bound`]). Reads before the input
    /// started are skipped.
    #[test]
    fn constant_velocity_is_classical_doppler() {
        let block = 64;
        let w = std::f64::consts::TAU * 0.01;
        let s = [0.3, -0.25, 0.0, 0.45];
        let d0 = [200.3, 900.7, 333.25, 150.0];
        let mut line = Owned::new(Propagation::<D4>::new(8_000, 0.5, 1e9));
        line.parts().0.snap(lanes(d0));
        let bound = cubic_bound(w * w * w) + 1e-9;
        for n in 0..3_000usize {
            if n % block == 0 {
                let t: [f64; 4] = core::array::from_fn(|k| d0[k] + s[k] * (n + block) as f64);
                line.parts().0.set_target(lanes(t), block);
            }
            let y = get(line.tick(D4::splat((w * n as f64).sin())));
            for k in 0..4 {
                let dn = d0[k] + s[k] * (n + 1) as f64;
                if n as f64 - dn < 2.0 {
                    continue;
                }
                let want = (w * (1.0 - s[k]) * n as f64 - w * (d0[k] + s[k])).sin();
                assert!((y[k] - want).abs() <= bound, "lane {k} n {n}: {} vs {want}", y[k]);
            }
        }
    }

    /// Slew limit: a ramp input `x[n] = n` is read exactly by the cubic (it reproduces
    /// lines), so `y[n] = n - D_n` shows the delay itself. Jumps of +-40 samples with
    /// `max_slew = 0.5` and 32-frame blocks (reach 16 per block) glide at 0.5 per sample
    /// for two blocks, then cover the remaining 8 at 8/32 per sample. A 10-sample move
    /// fits one block (10/32 per sample). So `|y[n] - y[n - 1] - 1| <= 0.5`, a pitch
    /// ratio within `1 +- max_slew`.
    #[test]
    fn slew_limit_bounds_the_ramp() {
        let block = 32;
        let start = 256;
        let target = [140.0, 60.0, 110.0, 100.0];
        let mut line = Owned::new(Propagation::<D4>::new(1_000, 0.5, 1e6));
        line.parts().0.snap(D4::splat(100.0));
        let delay = |k: usize, n: usize| -> f64 {
            if n < start {
                return 100.0;
            }
            let m = (n - start + 1) as f64;
            match k {
                0 if m <= 64.0 => 100.0 + 0.5 * m,
                0 => (132.0 + 0.25 * (m - 64.0)).min(140.0),
                1 if m <= 64.0 => 100.0 - 0.5 * m,
                1 => (68.0 - 0.25 * (m - 64.0)).max(60.0),
                2 => (100.0 + 10.0 / 32.0 * m).min(110.0),
                _ => 100.0,
            }
        };
        let mut prev = [0.0; 4];
        for n in 0..1_000usize {
            if n % block == 0 {
                let t = if n < start { D4::splat(100.0) } else { lanes(target) };
                line.parts().0.set_target(t, block);
            }
            let y = get(line.tick(D4::splat(n as f64)));
            for k in 0..4 {
                if n >= 200 {
                    let want = n as f64 - delay(k, n);
                    assert!((y[k] - want).abs() < 1e-9, "lane {k} n {n}: {} vs {want}", y[k]);
                    assert!(
                        (y[k] - prev[k] - 1.0).abs() <= 0.5 + 1e-9,
                        "lane {k} n {n}: slope {}",
                        y[k] - prev[k]
                    );
                }
                prev[k] = y[k];
            }
        }
    }

    /// Teleports: lanes 1 and 2 jump by thousands of samples (over `teleport = 1000`), so
    /// for one block of `B` frames the output is `y = new + w (old - new)` with old
    /// weight `w = (B - j) / B` at the block's `j`-th sample, both reads at fixed integer
    /// delays (exact: `x[n - D]`), then `x[n - D_new]`. Lane 0 holds and lane 3 glides
    /// (under the threshold), untouched by the crossfade. A sample-to-sample change of the
    /// crossfade is `(1 - w_n) da + w_n db + (w_{n-1} - w_n)(a - b)`, at most
    /// `2 sin(w/2) + 2 / B` for a unit sine of frequency `w`, which is under 0.05 here
    /// where a hard switch can jump by up to 2.
    #[test]
    fn teleport_crossfades_without_jumps() {
        let block = 128usize;
        let w = std::f64::consts::TAU * 200.0 / 48_000.0;
        let x = |n: i64| if n < 0 { 0.0 } else { (w * n as f64).sin() };
        let before = [50.0, 50.0, 3000.0, 50.0];
        let after = [50.0, 3000.0, 60.0, 70.0];
        let k0 = 4_096usize;
        let mut line = Owned::new(Propagation::<D4>::new(4_000, 0.5, 1000.0));
        line.parts().0.snap(lanes(before));
        let jump_bound = 2.0 * (w / 2.0).sin() + 2.0 / block as f64;
        assert!(jump_bound < 0.05);
        let glide = cubic_bound(w * w * w) + 1e-12;
        let mut prev = [0.0; 4];
        for n in 0..k0 + 3 * block {
            if n % block == 0 {
                line.parts()
                    .0
                    .set_target(lanes(if n < k0 { before } else { after }), block);
                assert_eq!(line.parts().0.fading(), n == k0, "n {n}");
            }
            let y = get(line.tick(D4::splat(x(n as i64))));
            let n_i = n as i64;
            if n >= k0 {
                let j = (n - k0 + 1).min(block) as f64;
                let wt = (block as f64 - j) / block as f64;
                for k in 1..3 {
                    let (a, b) = (x(n_i - before[k] as i64), x(n_i - after[k] as i64));
                    let want = b + wt * (a - b);
                    assert!((y[k] - want).abs() < 1e-12, "lane {k} n {n}: {} vs {want}", y[k]);
                    assert!(
                        (y[k] - prev[k]).abs() <= jump_bound,
                        "lane {k} n {n}: jump {}",
                        y[k] - prev[k]
                    );
                }
                let d3 = 50.0 + 20.0 * j / block as f64;
                let want3 = (w * (n as f64 - d3)).sin();
                assert!((y[3] - want3).abs() <= glide, "lane 3 n {n}: {} vs {want3}", y[3]);
            }
            if n >= 3000 + 4 {
                assert!((y[0] - x(n_i - 50)).abs() < 1e-12, "lane 0 n {n}");
            }
            prev = y;
        }
        assert!(!line.parts().0.fading());
    }

    /// A new voice in a lane: after `clear_lane` and `snap_lane` it is silent until its own
    /// time of flight, then exact (a constant input reads back exactly), while the other
    /// lanes keep their old signal and delay.
    #[test]
    fn new_voice_does_not_replay_old() {
        let mut line = Owned::new(Propagation::<D4>::new(1_000, 0.5, 100.0));
        line.parts().0.snap(D4::splat(100.0));
        for _ in 0..500 {
            line.tick(D4::ONE);
        }
        let (node, buf) = line.parts();
        node.clear_lane(buf, 1);
        node.snap_lane(1, 200.0);
        let input = lanes([1.0, 2.0, 1.0, 1.0]);
        for n in 0..400usize {
            let y = get(line.tick(input));
            assert_eq!([y[0], y[2], y[3]], [1.0; 3], "n {n}");
            // Sample `n` reads the new voice at `n - 200` exactly (fraction 0: `y1`).
            let want = if n < 200 { 0.0 } else { 2.0 };
            assert_eq!(y[1], want, "n {n}");
        }
    }

    /// `set_target_with`: a ramp of `R = 4 B` frames re-issued every block with the frames
    /// left (`4B, 3B, 2B, B`) moves the delay in one straight line, `d0 + (T - d0) j / R`
    /// after `j` frames (lane 0: 60 samples, 15 per block, under the slew reach 16). The
    /// mask, not the distance, picks teleports: lane 1 moves 2 samples but crossfades (then
    /// sits at the target), lane 2 moves 5000 (past `teleport = 1000`) but glides at the
    /// slew limit, `0.5 j`. Lane 3 holds.
    #[test]
    fn set_target_with_spreads_ramps_and_takes_teleports() {
        let block = 32usize;
        let mut line = Owned::new(Propagation::<D4>::new(8_000, 0.5, 1000.0));
        line.parts().0.snap(D4::splat(100.0));
        let target = lanes([160.0, 102.0, 5100.0, 100.0]);
        let mask = lanes([0.0, 1.0, 0.0, 0.0]).cmp_gt(D4::ZERO);
        let none = D4::ZERO.cmp_gt(D4::ONE);
        for b in 0..4 {
            let ramp = D4::splat(((4 - b) * block) as f64);
            line.parts()
                .0
                .set_target_with(target, block, ramp, if b == 0 { mask } else { none });
            assert_eq!(line.parts().0.fading(), b == 0, "block {b}");
            for _ in 0..block {
                line.tick(D4::ZERO);
            }
            let d = get(line.parts().0.delay());
            let j = ((b + 1) * block) as f64;
            assert!(
                (d[0] - (100.0 + 60.0 * j / (4 * block) as f64)).abs() < 1e-9,
                "block {b}: {}",
                d[0]
            );
            assert!((d[1] - 102.0).abs() < 1e-12, "block {b}: {}", d[1]);
            assert!((d[2] - (100.0 + 0.5 * j)).abs() < 1e-9, "block {b}: {}", d[2]);
            assert_eq!(d[3], 100.0);
        }
    }

    /// The pitch-only ratio is `c / (c + v)`, and the delay line's `1 - v / c` differs
    /// from it by exactly `(v / c)^2 / (1 + v / c)`: second order.
    #[test]
    fn doppler_ratio_is_moving_source_formula() {
        let c = 343.0;
        let v = [-60.0, -5.0, 5.0, 60.0];
        let ratio = get(doppler_ratio(lanes(v), c));
        for k in 0..4 {
            let b = v[k] / c;
            assert!((ratio[k] - 1.0 / (1.0 + b)).abs() < 1e-15, "{}", ratio[k]);
            assert!((ratio[k] - (1.0 - b) - b * b / (1.0 + b)).abs() < 1e-15);
        }
    }
}

// ---- motion ----

mod motion {
    use thermite::prelude::*;
    use thermite_dsp::node::{Node, Owned};
    use thermite_audio::spatial::distance::speed_of_sound;
    use thermite_audio::spatial::motion::{MotionBlock, MotionConfig, MotionMode, Smoother, Snapshot};
    use thermite_audio::spatial::propagation::Propagation;
    type D4 = thermite::backend::scalar::f64x4;

    const FS: f64 = 48_000.0;
    const B: usize = 128;
    /// 60 Hz updates at 48 kHz: 800 samples apart.
    const EVERY: i64 = 800;

    fn get(v: D4) -> [f64; 4] {
        let mut o = [0.0; 4];
        v.copy_to_slice(&mut o);
        o
    }

    fn pos(m: &MotionBlock<D4>, lane: usize) -> [f64; 3] {
        [0, 1, 2].map(|c| get(m.position[c])[lane])
    }

    fn teleports(m: &MotionBlock<D4>) -> [bool; 4] {
        let t = get(m.teleport.select(D4::ONE, D4::ZERO));
        t.map(|v| v != 0.0)
    }

    fn line(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
        [0, 1, 2].map(|c| a[c] + b[c] * t)
    }

    fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    fn smoother(modes: [MotionMode; 4], cfg: MotionConfig<f64>) -> Smoother<D4> {
        let mut s = Smoother::new(cfg, modes[0]);
        for (lane, m) in modes.into_iter().enumerate() {
            s.set_mode(lane, m);
            assert_eq!(s.mode(lane), m);
        }
        s
    }

    /// Interpolate on a straight line `a + b t` (t in samples): every snapshot is on the
    /// line, so linear interpolation of the bracketing pair, cubic Hermite with the line's
    /// own velocity (which reproduces lines), and the extrapolation past the newest
    /// snapshot when it is late (from its given or differenced velocity) all return the
    /// line itself at the render time `te - lag`, lag one interval. Lanes 0 and 2 update on
    /// time, lanes 1 and 3 with stamps jittered by up to 150 samples. Lanes 2 and 3 carry
    /// velocities (Hermite). Snapshots arrive at the first block start at or after their
    /// stamp. The only teleport is the first snapshot.
    #[test]
    fn interpolate_follows_line_with_lag() {
        let a = [12.0, -4.0, 1.5];
        let b = [3.0e-4, -2.0e-4, 5.0e-5];
        let jitter = [0i64, 137, -91, 40, -150];
        let stamp = |lane: usize, k: usize| EVERY * k as i64 + if lane % 2 == 1 { jitter[k % 5] } else { 0 };
        let mut sm = smoother([MotionMode::Interpolate; 4], MotionConfig::new(FS, 60.0));
        let mut next = [0usize; 4];
        for blk in 0..200 {
            let now = sm.clock();
            for lane in 0..4 {
                while stamp(lane, next[lane]) <= now {
                    let at = stamp(lane, next[lane]);
                    let velocity = (lane >= 2).then(|| b.map(|v| v * FS));
                    assert!(sm.push(
                        lane,
                        Snapshot {
                            at,
                            position: line(a, b, at as f64),
                            velocity
                        }
                    ));
                    next[lane] += 1;
                }
            }
            let m = sm.update(B);
            assert_eq!(teleports(&m), [blk == 0; 4], "block {blk}");
            assert_eq!(get(m.ramp), [B as f64; 4]);
            let tr = (now + B as i64 - EVERY) as f64;
            if tr < 0.0 {
                continue;
            }
            for lane in 0..4 {
                // One snapshot without a velocity says nothing about the motion.
                if lane < 2 && next[lane] < 2 {
                    continue;
                }
                let want = line(a, b, tr);
                assert!(
                    dist(pos(&m, lane), want) < 1e-9,
                    "block {blk} lane {lane}: {:?} vs {want:?}",
                    pos(&m, lane)
                );
            }
        }
    }

    /// Extrapolate: dead reckoning `p0 + v0 (t - t0)` at the block end `te` (no lag) is the
    /// line itself on constant velocity: lane 0 (velocities given) from the first block,
    /// lane 1 (differenced) once its second snapshot's blend from the zero-velocity start
    /// is over. Lane 2 turns: snapshots `k < 6` follow `a + v1 t`, from `T = 4800` they
    /// follow `p(T) + v2 (t - T)` (velocities given). The turn arrives at the block start
    /// `S = 4864`. From there the output is `new + (old - new) w`, `old` the line it was on
    /// (its tangent at `S`), `w = 1 - s^2 (3 - 2s)`, `s = (te - S) / C` with correction `C =
    /// 600`: no step at the switch (`w = 1` at `te = S`, zero slope there, so velocity is
    /// continuous too), within `(3s^2 - 2s^3) |new - old|` of the old path in the first
    /// block, and exactly on the new path from `S + C` (before the next snapshot at 5632).
    /// Lane 3: the line with jittered stamps, velocities given.
    #[test]
    fn extrapolate_is_exact_and_continuous() {
        let a = [-30.0, 8.0, 2.0];
        let v1 = [4.0e-4, 1.0e-4, 0.0];
        let v2 = [-1.0e-4, 5.0e-4, 1.0e-4];
        let turn = 4800i64;
        let pt = line(a, v1, turn as f64);
        let path = |t: f64| {
            if t < turn as f64 {
                line(a, v1, t)
            } else {
                line(pt, v2, t - turn as f64)
            }
        };
        let jitter = [0i64, 137, -91, 40, -150];
        let cfg = MotionConfig {
            correction: 600.0,
            ..MotionConfig::new(FS, 60.0)
        };
        let mut sm = smoother([MotionMode::Extrapolate; 4], cfg);
        let mut next = [0usize; 4];
        let stamp = |lane: usize, k: usize| EVERY * k as i64 + if lane == 3 { jitter[k % 5] } else { 0 };
        let s_at = 4864i64;
        let c = 600.0;
        for blk in 0..120 {
            let now = sm.clock();
            for lane in 0..4 {
                while stamp(lane, next[lane]) <= now {
                    let at = stamp(lane, next[lane]);
                    let (p, v) = if lane == 2 {
                        (path(at as f64), if at < turn { v1 } else { v2 })
                    } else {
                        (line(a, v1, at as f64), v1)
                    };
                    let velocity = (lane != 1).then(|| v.map(|x| x * FS));
                    assert!(sm.push(
                        lane,
                        Snapshot {
                            at,
                            position: p,
                            velocity
                        }
                    ));
                    next[lane] += 1;
                }
            }
            let m = sm.update(B);
            assert_eq!(teleports(&m), [blk == 0; 4], "block {blk}");
            let te = (now + B as i64) as f64;
            for lane in [0, 3] {
                assert!(dist(pos(&m, lane), line(a, v1, te)) < 1e-9, "block {blk} lane {lane}");
            }
            // Lane 1: second snapshot at 896, blend over by 1496.
            if te >= 896.0 + c {
                assert!(dist(pos(&m, 1), line(a, v1, te)) < 1e-9, "block {blk} lane 1");
            }
            let got = pos(&m, 2);
            let old = line(a, v1, te);
            if now < s_at {
                assert!(dist(got, old) < 1e-9, "block {blk} lane 2");
                continue;
            }
            let new = path(te);
            let s = ((te - s_at as f64) / c).min(1.0);
            let w = 1.0 - s * s * (3.0 - 2.0 * s);
            let want = [0, 1, 2].map(|k| new[k] + (old[k] - new[k]) * w);
            assert!(dist(got, want) < 1e-9, "block {blk}: {got:?} vs {want:?}");
            if now == s_at {
                let gap = dist(new, old);
                assert!(dist(got, old) <= (3.0 * s * s - 2.0 * s * s * s) * gap + 1e-12);
                assert!(dist(got, old) < 0.2 * gap, "a hard switch would step by {gap}");
            }
            if te >= s_at as f64 + c {
                assert!(dist(got, new) < 1e-9, "block {blk}: not on the new path");
            }
        }
    }

    /// Hold: after a snapshot arrives at block start `S` (stamp `t`), the lane moves in a
    /// straight line from where it was to the snapshot, arriving at the next expected update
    /// `t + 800`. `ramp` is the frames left, `max(t + 800 - now, B)`, and `fraction(B)` is
    /// `B / ramp`. Lanes 0 and 2 update on time, 1 and 3 333 samples early. The
    /// snapshots step around a 2 m circle (0.2 m apart, under the 1 m slack: no teleports
    /// after the first, which lands directly).
    #[test]
    fn hold_ramps_over_the_interval() {
        let mut sm = smoother([MotionMode::Hold; 4], MotionConfig::new(FS, 60.0));
        let offset = [0i64, -333, 0, -333];
        let point = |k: usize| {
            let a = 0.1 * k as f64;
            [2.0 * a.cos(), 2.0 * a.sin(), 0.5]
        };
        let mut next = [0usize; 4];
        // Per lane: ramp start position, its block start, the target and its arrival.
        let mut from = [[0.0; 3]; 4];
        let mut start = [0i64; 4];
        let mut goal = [[0.0; 3]; 4];
        let mut arrive = [0i64; 4];
        let mut prev = [[0.0; 3]; 4];
        for blk in 0..100 {
            let now = sm.clock();
            for lane in 0..4 {
                while EVERY * next[lane] as i64 + offset[lane] <= now {
                    let at = EVERY * next[lane] as i64 + offset[lane];
                    assert!(sm.push(
                        lane,
                        Snapshot {
                            at,
                            position: point(next[lane]),
                            velocity: None
                        }
                    ));
                    // The first snapshot lands directly.
                    let p = point(next[lane]);
                    (from[lane], start[lane], goal[lane], arrive[lane]) =
                        (if next[lane] == 0 { p } else { prev[lane] }, now, p, at + EVERY);
                    next[lane] += 1;
                }
            }
            let m = sm.update(B);
            assert_eq!(teleports(&m), [blk == 0; 4], "block {blk}");
            let ramp = get(m.ramp);
            let frac = get(m.fraction(B));
            for lane in 0..4 {
                let te = now + B as i64;
                let left = if blk == 0 {
                    B as i64
                } else {
                    (arrive[lane] - now).max(B as i64)
                };
                assert_eq!(ramp[lane], left as f64, "block {blk} lane {lane}");
                assert!((frac[lane] - B as f64 / left as f64).abs() < 1e-15);
                let want = if blk == 0 || te >= arrive[lane] {
                    goal[lane]
                } else {
                    let f = (te - start[lane]) as f64 / (arrive[lane] - start[lane]) as f64;
                    [0, 1, 2].map(|c| from[lane][c] + (goal[lane][c] - from[lane][c]) * f)
                };
                let got = pos(&m, lane);
                assert!(dist(got, want) < 1e-10, "block {blk} lane {lane}: {got:?} vs {want:?}");
                assert_eq!([0, 1, 2].map(|c| get(m.target[c])[lane]), goal[lane]);
                prev[lane] = got;
            }
        }
    }

    /// Teleports are judged against the motion. Lanes 0 and 1: a 300 m/s projectile at 60
    /// Hz moves 5 m per update (700 samples of delay, past a fixed 256-sample threshold)
    /// and is never a jump: with velocities given (lane 0) the prediction is exact from the
    /// second snapshot, differenced (lane 1) from the third (the second has no velocity to
    /// predict with, so it counts as a jump: give velocities to fast spawns). Lanes 2
    /// (Extrapolate) and 3 (Interpolate): a 1.5 m/s walker (velocities given) that jumps 20 m
    /// at stamp 4000. Extrapolate flags the block the jump arrives (block start 4096) and is
    /// at once on the new line. Interpolate flags the block whose render time `te - 800`
    /// crosses 4000 (block start 4736) and is then on the new line too.
    #[test]
    fn teleport_is_relative_to_motion() {
        let modes = [
            MotionMode::Extrapolate,
            MotionMode::Extrapolate,
            MotionMode::Extrapolate,
            MotionMode::Interpolate,
        ];
        let mut sm = smoother(modes, MotionConfig::new(FS, 60.0));
        let shot_v = [300.0 / FS, 0.0, 0.0];
        let walk_v = [0.0, 1.5 / FS, 0.0];
        let a = [-20.0, 3.0, 1.0];
        let hop = 4000i64;
        let walker = |t: f64| {
            let p = line(a, walk_v, t);
            if t >= hop as f64 { [p[0] + 20.0, p[1], p[2]] } else { p }
        };
        let mut k = 0usize;
        for blk in 0..60 {
            let now = sm.clock();
            while EVERY * k as i64 <= now {
                let at = EVERY * k as i64;
                let shot = line(a, shot_v, at as f64);
                sm.push(
                    0,
                    Snapshot {
                        at,
                        position: shot,
                        velocity: Some(shot_v.map(|v| v * FS)),
                    },
                );
                sm.push(
                    1,
                    Snapshot {
                        at,
                        position: shot,
                        velocity: None,
                    },
                );
                for lane in [2, 3] {
                    sm.push(
                        lane,
                        Snapshot {
                            at,
                            position: walker(at as f64),
                            velocity: Some(walk_v.map(|v| v * FS)),
                        },
                    );
                }
                k += 1;
            }
            let m = sm.update(B);
            let te = (now + B as i64) as f64;
            let t = teleports(&m);
            assert_eq!(t[0], blk == 0, "block {blk}");
            // Lane 1's second snapshot arrives at block start 896 (block 7).
            assert_eq!(t[1], blk == 0 || blk == 7, "block {blk}");
            assert_eq!(t[2], blk == 0 || now == 4096, "block {blk}");
            assert_eq!(t[3], blk == 0 || now == 4736, "block {blk}");
            assert!(dist(pos(&m, 0), line(a, shot_v, te)) < 1e-9);
            if now >= 4096 {
                assert!(dist(pos(&m, 2), walker(te)) < 1e-9, "block {blk}");
            }
            let tr = te - EVERY as f64;
            if tr >= 0.0 {
                assert!(
                    dist(pos(&m, 3), walker(tr)) < 1e-9,
                    "block {blk}: {:?} vs {:?}",
                    pos(&m, 3),
                    walker(tr)
                );
            }
        }
    }

    /// Per block, the phase a sine gains through the delay line, from the `(sin, cos)` pair
    /// of lanes `lanes` (one voice in two lanes): `atan2` per sample, unwrapped per sample
    /// (each step is under pi), summed over each block, divided by `B`: the block's mean
    /// frequency (rad/sample).
    struct Phase {
        raw: f64,
    }

    impl Phase {
        fn step(&mut self, y: [f64; 4], lanes: [usize; 2]) -> f64 {
            let r = y[lanes[0]].atan2(y[lanes[1]]);
            let d = (r - self.raw + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
            self.raw = r;
            d
        }
    }

    /// The amplitude of the `hz` component of a block-rate series (block rate `FS / B`).
    fn component(r: &[f64], hz: f64) -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        for (k, v) in r.iter().enumerate() {
            let a = std::f64::consts::TAU * hz * k as f64 * B as f64 / FS;
            re += v * a.cos();
            im -= v * a.sin();
        }
        2.0 * (re * re + im * im).sqrt() / r.len() as f64
    }

    /// End to end: a source passing at 100 m/s, 15 m off its line, positions at 60 Hz
    /// (no velocities), through `Smoother -> Propagation` (delay `r fs / c`, targets at block
    /// ends) playing a 500 Hz sine as a `(sin, cos)` lane pair: lanes 0-1 Interpolate,
    /// lanes 2-3 Extrapolate. The raw path (the newest snapshot as each block's target,
    /// `set_target`, no smoother) runs in a second line.
    ///
    /// Derivation: sample `n` reads at delay `D_n`, ramped linearly within the block to the
    /// target at the block's last sample, so the phase gained over block `b` is exactly
    /// `w (B - (D_b - D_{b-1}))`, `D_b` the target at the block end `te`: `r(te - 800) fs / c`
    /// for Interpolate (exact on a line, lag one interval) and `r(te) fs / c` for
    /// Extrapolate (exact on constant velocity). Measured, it is off only by the cubic
    /// read's error `e = cubic_bound(w^3)` on each of the two lanes, which turns the read
    /// `(cos, sin)` by at most `asin(sqrt(2) e)`. The block's phase gain telescopes, so its
    /// mean frequency is within `2 asin(sqrt(2) e) / B` of the analytic secant over a
    /// one-second window (60 updates, 375 blocks), and the window's 60 Hz component is at
    /// most twice that. The raw path moves the delay only when a snapshot arrives: each
    /// update moves its target by under the fixed 256-sample teleport and under
    /// `64 (6.25 - 2) = 272`, which the slew limit (0.5, 64 per block) covers with two
    /// blocks of the 6.25-block interval to spare, so every 7 consecutive blocks hold one where the delay
    /// does not move at all: mean frequency `w` (to the same bound) instead of the Doppler
    /// value, so it pulses at 60 Hz. (Precondition, checked: each update moves the raw target by
    /// at most `100 / c * 800 = 233.1` samples.)
    #[test]
    fn smoothed_motion_has_no_update_rate_warble() {
        let c = speed_of_sound(20.0, 50.0, 101.325);
        let w = std::f64::consts::TAU * 500.0 / FS;
        let start = [-120.0, 15.0, 0.0];
        let vel = [100.0 / FS, 0.0, 0.0];
        let delay = |t: f64| {
            let p = line(start, vel, t);
            (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() * FS / c
        };
        let modes = [
            MotionMode::Interpolate,
            MotionMode::Interpolate,
            MotionMode::Extrapolate,
            MotionMode::Extrapolate,
        ];
        let mut sm = smoother(modes, MotionConfig::new(FS, 60.0));
        let mut new = Owned::new(Propagation::<D4>::new(20_000, 0.5, 256.0));
        let mut old = Owned::new(Propagation::<D4>::new(20_000, 0.5, 256.0));
        // The window starts after the first time of flight (r(0) = 121 m, 133 blocks).
        let (w0, blocks) = (140usize, 375usize);
        // Old-path precondition: per-update target moves.
        let mut most = 0.0f64;
        for k in 0..(((w0 + blocks + 1) * B) as i64 / EVERY + 1) {
            most = most.max((delay(((k + 1) * EVERY) as f64) - delay((k * EVERY) as f64)).abs());
        }
        assert!(
            most < 256.0 && most < 0.5 * B as f64 * (EVERY as f64 / B as f64 - 2.0),
            "{most}"
        );

        let e = super::propagation::cubic_bound(w * w * w);
        let bound = 2.0 * (2f64.sqrt() * e).asin() / B as f64 + 1e-9;
        let (mut pn, mut pe, mut po) = (Phase { raw: 0.0 }, Phase { raw: 0.0 }, Phase { raw: 0.0 });
        let (mut ri, mut re, mut ro) = (Vec::new(), Vec::new(), Vec::new());
        let mut newest = line(start, vel, 0.0);
        let mut k = 0i64;
        let mut n = 0usize;
        for blk in 0..w0 + blocks + 1 {
            let now = sm.clock();
            while EVERY * k <= now {
                let at = EVERY * k;
                newest = line(start, vel, at as f64);
                for lane in 0..4 {
                    sm.push(
                        lane,
                        Snapshot {
                            at,
                            position: newest,
                            velocity: None,
                        },
                    );
                }
                k += 1;
            }
            let m = sm.update(B);
            let mut r = [0.0; 4];
            for (lane, r) in r.iter_mut().enumerate() {
                let p = pos(&m, lane);
                *r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            }
            let d = D4::from_slice(&r) * D4::splat(FS / c);
            let r_old = (newest[0] * newest[0] + newest[1] * newest[1] + newest[2] * newest[2]).sqrt();
            if blk == 0 {
                new.parts().0.snap(d);
                old.parts().0.snap(D4::splat(r_old * FS / c));
            } else {
                new.parts().0.set_target_with(d, B, m.ramp, m.teleport);
                old.parts().0.set_target(D4::splat(r_old * FS / c), B);
            }
            let (mut gi, mut ge, mut go) = (0.0, 0.0, 0.0);
            for _ in 0..B {
                let (s, co) = (w * n as f64).sin_cos();
                let x = D4::from_slice(&[s, co, s, co]);
                let (yn, yo) = (get(new.tick(x)), get(old.tick(x)));
                gi += pn.step(yn, [0, 1]);
                ge += pe.step(yn, [2, 3]);
                go += po.step(yo, [0, 1]);
                n += 1;
            }
            if blk <= w0 {
                continue;
            }
            let te = ((blk + 1) * B) as f64;
            let secant = |d: &dyn Fn(f64) -> f64| w * (1.0 - (d(te) - d(te - B as f64)) / B as f64);
            let lagged = |t: f64| delay(t - EVERY as f64);
            ri.push(gi / B as f64 - secant(&lagged));
            re.push(ge / B as f64 - secant(&delay));
            ro.push(go / B as f64 - secant(&delay));
            assert!(
                ri.last().unwrap().abs() <= bound,
                "block {blk}: interpolate off by {}",
                ri.last().unwrap()
            );
            assert!(
                re.last().unwrap().abs() <= bound,
                "block {blk}: extrapolate off by {}",
                re.last().unwrap()
            );
        }
        let hz = FS / std::f64::consts::TAU;
        let (ai, ae, ao) = (component(&ri, 60.0), component(&re, 60.0), component(&ro, 60.0));
        println!(
            "60 Hz frequency warble: interpolate {:.2e} Hz, extrapolate {:.2e} Hz, raw per-block path {:.1} Hz (bound {:.2e} Hz)",
            ai * hz,
            ae * hz,
            ao * hz,
            2.0 * bound * hz
        );
        assert!(ai <= 2.0 * bound && ae <= 2.0 * bound);
        assert!(ao > 2.0 * bound);
        // The raw path: one still block (mean frequency w) in every 7.
        let still: Vec<bool> = ro
            .iter()
            .enumerate()
            .map(|(j, r)| {
                let te = ((w0 + 2 + j) * B) as f64;
                let doppler = w * (1.0 - (delay(te) - delay(te - B as f64)) / B as f64);
                (r + doppler - w).abs() <= bound
            })
            .collect();
        for win in still.windows(7) {
            assert!(win.iter().any(|&s| s), "old path: no still block in {win:?}");
        }
    }
}

// ---- binaural ----

use thermite_dsp::resample::resample;
use thermite_audio::spatial::binaural::{fit_bin, magls_error};

type P4 = thermite::backend::scalar::f64x4;

/// `count` near-uniform directions: the Fibonacci (golden-angle) spiral.
fn sphere(count: usize) -> Vec<[f64; 3]> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    (0..count)
        .map(|i| {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / count as f64;
            let r = (1.0 - z * z).sqrt();
            let phi = golden * i as f64;
            [r * phi.cos(), r * phi.sin(), z]
        })
        .collect()
}

/// A target that a 3rd-order SN3D bus represents exactly, `h_d = sum_n Y_n(d) H_n`
/// built with the hand-written SN3D table, is recovered by the unregularized least
/// squares fit: the normal equations have the exact solution `H`, so the only error is
/// rounding in forming and solving them (well conditioned on 240 spread directions,
/// `1e-9` relative leaves several orders of margin).
#[test]
fn binaural_least_squares_recovers_representable_target() {
    let dirs = sphere(240);
    let (want_r, want_i) = (noise(16, 3), noise(16, 4));
    let mut tr = vec![0.0; dirs.len()];
    let mut ti = vec![0.0; dirs.len()];
    for (d, dir) in dirs.iter().enumerate() {
        let y = sn3d_reference(*dir);
        tr[d] = (0..16).map(|n| y[n] * want_r[n]).sum();
        ti[d] = (0..16).map(|n| y[n] * want_i[n]).sum();
    }
    let zero = [0.0; 16];
    let (hr, hi, _) = fit_bin::<P4, 3, 16>(&dirs, &tr, &ti, (&zero, &zero), 0, 0.0);
    let scale: f64 = want_r.iter().chain(&want_i).map(|v| v.abs()).sum();
    for n in 0..16 {
        assert!(
            (hr[n] - want_r[n]).abs() <= 1e-9 * scale,
            "re {n}: {} vs {}",
            hr[n],
            want_r[n]
        );
        assert!(
            (hi[n] - want_i[n]).abs() <= 1e-9 * scale,
            "im {n}: {} vs {}",
            hi[n],
            want_i[n]
        );
    }
}

/// MagLS alternates two exact minimizations of `J(H, phi) = ||Y H - |h| e^{i phi}||^2`:
/// the least squares fit over `H` (unregularized here) and the phase step over `phi`,
/// where `min_phi J = sum_d (|Y H|_d - |h|_d)^2`. So the magnitude error after each
/// iteration never increases, and started from the plain least squares fit it ends no
/// worse than that fit's own magnitude error. Targets are random complex values per
/// direction, far from what order 3 can represent.
#[test]
fn binaural_magls_never_increases_magnitude_error() {
    let dirs = sphere(300);
    let (tr, ti) = (noise(dirs.len(), 7), noise(dirs.len(), 8));
    let mag: Vec<f64> = (0..dirs.len())
        .map(|d| (tr[d] * tr[d] + ti[d] * ti[d]).sqrt())
        .collect();
    let zero = [0.0; 16];
    let (lr, li, _) = fit_bin::<P4, 3, 16>(&dirs, &tr, &ti, (&zero, &zero), 0, 0.0);
    let ls_error = magls_error::<P4, 3, 16>(&dirs, &lr, &li, &mag);
    let (_, _, errors) = fit_bin::<P4, 3, 16>(&dirs, &tr, &ti, (&lr, &li), 12, 0.0);
    let tol = 1e-12 * ls_error;
    assert!(
        errors[0] <= ls_error + tol,
        "first {} vs least squares {ls_error}",
        errors[0]
    );
    for w in errors.windows(2) {
        assert!(w[1] <= w[0] + tol, "increased: {} -> {}", w[0], w[1]);
    }
    assert!(
        errors[errors.len() - 1] < ls_error,
        "MagLS should improve on least squares"
    );
}

/// A 5 kHz tone resampled 44.1 -> 48 kHz: the Kaiser-windowed sinc (beta 10, about 100
/// dB stopband by Kaiser's formula, so passband ripple near `1e-5`) passes it with gain
/// within that ripple of 1 and exact phase (the kernel is symmetric about each output
/// instant), so interior samples (32 input samples clear of the ends) match `sin(2 pi f
/// m / 48000)` to well within `1e-4`.
#[test]
fn binaural_resample_preserves_tone() {
    let (from, to, f) = (44_100.0, 48_000.0, 5_000.0);
    let x: Vec<f64> = (0..4410)
        .map(|n| (std::f64::consts::TAU * f * n as f64 / from).sin())
        .collect();
    let y = resample(&x, from, to);
    assert_eq!(y.len(), 4800);
    for m in 40..4760 {
        let want = (std::f64::consts::TAU * f * m as f64 / to).sin();
        assert!((y[m] - want).abs() < 1e-4, "sample {m}: {} vs {want}", y[m]);
    }
}

/// `HrirSet::from_spherical_degrees` uses the SOFA convention (azimuth counterclockwise
/// from the front, elevation up): 90 deg azimuth is +y (left), 180 is -x, elevation 90
/// is +z. `resampled_to` resamples every response with the same table `resample`
/// builds, so each matches a standalone `resample` times `from / to` exactly, and the tap
/// count is `ceil(taps to / from)`. A smooth pulse clear of the ends keeps its sum (the
/// filter's DC gain) to 1e-4: the interpolation kernel's Kaiser window (beta 10) leaves
/// ripple near -100 dB, 1e-5.
#[test]
fn binaural_hrir_set_directions_and_resampling() {
    use thermite_audio::spatial::binaural::HrirSet;

    let angles = [(0.0, 0.0), (90.0, 0.0), (180.0, 0.0), (0.0, 90.0), (270.0, -45.0)];
    let want = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -0.5f64.sqrt(), -0.5f64.sqrt()],
    ];
    let taps = 64;
    let (left, right) = (noise(angles.len() * taps, 11), noise(angles.len() * taps, 12));
    let set = HrirSet::from_spherical_degrees(&angles, left.clone(), right.clone(), taps, 44_100.0);
    for (got, want) in set.directions.iter().zip(&want) {
        for i in 0..3 {
            assert!((got[i] - want[i]).abs() < 1e-15, "{got:?} vs {want:?}");
        }
    }
    let up = set.resampled_to(48_000.0);
    assert_eq!(up.taps, (64.0f64 * 48_000.0 / 44_100.0).ceil() as usize);
    assert_eq!(up.directions, set.directions);
    let scaled = |ir: &[f64]| -> Vec<f64> {
        let gain = 44_100.0 / 48_000.0;
        resample(ir, 44_100.0, 48_000.0).iter().map(|x| x * gain).collect()
    };
    for d in 0..angles.len() {
        assert_eq!(&up.left[d * up.taps..][..up.taps], &scaled(&left[d * taps..][..taps])[..]);
        assert_eq!(&up.right[d * up.taps..][..up.taps], &scaled(&right[d * taps..][..taps])[..]);
    }
    assert_eq!(set.resampled_to(44_100.0), set);

    // A Gaussian of deviation 4 samples: 1e-14 at the ends, 3e-9 at half the band.
    let pulse: Vec<f64> = (0..taps).map(|i| (-((i as f64 - 32.0) / 4.0).powi(2) / 2.0).exp()).collect();
    let sum: f64 = pulse.iter().sum();
    let one = HrirSet::from_spherical_degrees(&angles[..1], pulse.clone(), pulse, taps, 96_000.0);
    for rate in [48_000.0, 44_100.0, 192_000.0] {
        let got: f64 = one.resampled_to(rate).left.iter().sum();
        assert!((got / sum - 1.0).abs() < 1e-4, "{rate} Hz: {got} vs {sum}");
    }
}

/// The mirror `y -> -y` flips the sign of exactly the channels `mirror_odd` names, read
/// off the hand-written SN3D table at random directions.
#[test]
fn binaural_mirror_odd_channels() {
    use thermite_audio::spatial::binaural::mirror_odd;
    for dir in sphere(50) {
        let a = sn3d_reference(dir);
        let b = sn3d_reference([dir[0], -dir[1], dir[2]]);
        for n in 0..16 {
            let want = if mirror_odd(n) { -a[n] } else { a[n] };
            assert!((b[n] - want).abs() < 1e-12, "channel {n}");
        }
    }
}

#[cfg(feature = "realfft")]
mod mimo {
    use super::*;
    use thermite_dsp::conv::{MimoUpols, RealFft};
    use thermite_dsp::node::BlockSliceNode;

    /// `DecoderFilters` as a storage unit: `from_parts` accepts exactly `2 x channels x
    /// len` samples; `filter(e, c)` is `[ear][channel][tap]` (sample `(e * channels + c)
    /// * len + t` holds that index). `order` inverts `(order + 1)^2`. A round trip through
    /// little-endian `f32` bytes (one possible file format) rebuilds `to_f32` exactly,
    /// and `load_into` loads what `set_filters` loads (bit-identical decoder output).
    /// `ear_paths`: each ear's distance is `|p - ear|` with ears at `(0, +-r, 0)`, its
    /// direction the unit vector of `p - ear`. Far away, each ear's extra distance over
    /// `c` approaches `Bilateral::plane_wave_offset` (error ~`r^2 / (2 |p| c)`).
    #[test]
    fn bilateral_ear_paths() {
        use thermite_audio::spatial::binaural::{Bilateral, ear_paths};
        let bi = Bilateral::new();
        let r = bi.radius;
        for p in [[1.0, 0.5, 0.2], [-0.3, -2.0, 0.7], [0.0, 0.1, -0.05]] {
            let [l, rt] = ear_paths(P4::splat(p[0]), P4::splat(p[1]), P4::splat(p[2]), P4::splat(r));
            for (path, ey) in [(l, r), (rt, -r)] {
                let want = (p[0] * p[0] + (p[1] - ey) * (p[1] - ey) + p[2] * p[2]).sqrt();
                let got = path.distance.extract::<0>();
                assert!((got - want).abs() < 1e-12 * want, "distance {got} vs {want}");
                let dir = [path.x.extract::<0>(), path.y.extract::<0>(), path.z.extract::<0>()];
                let expect = [p[0] / want, (p[1] - ey) / want, p[2] / want];
                for i in 0..3 {
                    assert!((dir[i] - expect[i]).abs() < 1e-12, "direction {dir:?} vs {expect:?}");
                }
            }
        }
        let far = 1000.0;
        let d = [0.6f64, 0.64, 0.48];
        let [l, rt] = ear_paths(P4::splat(far * d[0]), P4::splat(far * d[1]), P4::splat(far * d[2]), P4::splat(r));
        for (ear, path) in [(0, l), (1, rt)] {
            let extra = (path.distance.extract::<0>() - far) / bi.speed_of_sound;
            let want = bi.plane_wave_offset(ear, d);
            let bound = r * r / (2.0 * far * bi.speed_of_sound) * 1.01;
            assert!((extra - want).abs() <= bound, "ear {ear}: {extra} vs {want}");
        }
    }

    #[test]
    fn decoder_filters_round_trip() {
        use thermite_audio::spatial::binaural::{DecoderFilters, set_filters};
        let (channels, len) = (16, 8);
        let data: Vec<f64> = (0..2 * channels * len).map(|i| i as f64 / 7.0).collect();
        assert!(DecoderFilters::from_parts(channels, len, 48_000.0, data[1..].to_vec()).is_none());
        assert!(DecoderFilters::from_parts(channels, len, 0.0, data.clone()).is_none());
        let f = DecoderFilters::from_parts(channels, len, 48_000.0, data.clone()).expect("valid parts");
        assert_eq!(f.order(), Some(3));
        assert_eq!(DecoderFilters::from_parts(5, len, 48_000.0, vec![0.0; 2 * 5 * len]).and_then(|g| g.order()), None);
        for (e, c, t) in [(0, 0, 0), (0, 15, 7), (1, 3, 2), (1, 15, 7)] {
            assert_eq!(f.filter(e, c)[t], ((e * channels + c) * len + t) as f64 / 7.0);
        }
        assert_eq!(f.ear(1)[0], (channels * len) as f64 / 7.0);

        let f32s = f.to_f32();
        let bytes: Vec<u8> = f32s.data().iter().flat_map(|v| v.to_le_bytes()).collect();
        let back: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let loaded = DecoderFilters::from_parts(f32s.channels(), f32s.taps(), f32s.sample_rate(), back).expect("valid parts");
        assert_eq!(loaded, f32s);

        let block = 8;
        let (mut a, mut b) = (MimoUpols::<P4, _>::with_real_fft(block, len, channels, 2), MimoUpols::<P4, _>::with_real_fft(block, len, channels, 2));
        let (mut buf_a, mut buf_b) = (vec![0.0; a.buffer_len()], vec![0.0; b.buffer_len()]);
        set_filters(&mut a, &mut buf_a, f.data(), len);
        f.load_into(&mut b, &mut buf_b);
        let input: Vec<f64> = (0..4 * block * channels).map(|i| ((i * 37 % 101) as f64 - 50.0) / 50.0).collect();
        let (mut out_a, mut out_b) = (vec![0.0; 4 * block * 2], vec![0.0; 4 * block * 2]);
        for (m, (oa, ob)) in out_a.chunks_exact_mut(block * 2).zip(out_b.chunks_exact_mut(block * 2)).enumerate() {
            let x = &input[m * block * channels..][..block * channels];
            a.process(&mut buf_a, x, oa);
            b.process(&mut buf_b, x, ob);
        }
        assert_eq!(out_a, out_b);
    }

    /// `MidSideDecoder` with left-ear filters `h_c` decodes left = `sum_c h_c * x_c` and
    /// right = `sum_c s_c h_c * x_c` (`s_c = -1` on mirror-odd channels), against the f64
    /// direct sums. Each of mid and side is a `MimoUpols` (bound as above, summed over its
    /// channels, and using all 16 channels' terms with `I = 16` covers both), and the final
    /// `M +- S` adds one rounding of `|M| + |S|`, bounded by the `scale` sums.
    #[test]
    fn mid_side_matches_direct_convolution() {
        use thermite_audio::spatial::binaural::{MidSideDecoder, mirror_odd};
        let (block, len, n, blocks) = (32usize, 80usize, 16usize, 10usize);
        let h: Vec<Vec<f64>> = (0..n).map(|c| noise(len, 60 + c as u64)).collect();
        let x: Vec<Vec<f64>> = (0..n).map(|c| noise(block * blocks, 80 + c as u64)).collect();
        let mut dec = MidSideDecoder::<P4, _>::with_real_fft(n, block, len);
        let mut buf = vec![0.0; dec.buffer_len()];
        let left: Vec<f64> = h.concat();
        dec.set_filters(&mut buf, &left, len);
        let frames: Vec<f64> = (0..block * blocks)
            .flat_map(|t| (0..n).map(move |c| (t, c)))
            .map(|(t, c)| x[c][t])
            .collect();
        let mut y = vec![0.0; block * blocks * 2];
        for (xs, ys) in frames.chunks_exact(block * n).zip(y.chunks_exact_mut(block * 2)) {
            dec.process(&mut buf, xs, ys);
        }

        let eps = f64::EPSILON / 2.0;
        let p_n = len.div_ceil(block);
        let rel = 3.0 * (2.0 * block as f64).log2() * 6.0 * eps + (n * p_n + 2) as f64 * eps;
        let gamma = (len * n) as f64 * 1.12e-16;
        let win = |c: usize, m: isize| -> f64 {
            let start = (m - 1) * block as isize;
            (start..start + 2 * block as isize)
                .filter(|&t| t >= 0)
                .map(|t| x[c][t as usize].powi(2))
                .sum::<f64>()
                .sqrt()
        };
        for ear in 0..2 {
            let mut want = vec![0.0; block * blocks];
            let mut scale = vec![0.0; block * blocks];
            for c in 0..n {
                let s = if ear == 1 && mirror_odd(c) { -1.0 } else { 1.0 };
                for t in 0..block * blocks {
                    for k in 0..len.min(t + 1) {
                        want[t] += s * h[c][k] * x[c][t - k];
                        scale[t] += (h[c][k] * x[c][t - k]).abs();
                    }
                }
            }
            for m in 0..blocks {
                let span = m * block..(m + 1) * block;
                let err = span
                    .clone()
                    .map(|t| (y[2 * t + ear] - want[t]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let reference = span.map(|t| ((gamma + eps) * scale[t]).powi(2)).sum::<f64>().sqrt();
                let mut bound = reference;
                for c in 0..n {
                    for p in 0..p_n {
                        let norm1: f64 = h[c][p * block..((p + 1) * block).min(len)]
                            .iter()
                            .map(|v| v.abs())
                            .sum();
                        bound += rel * norm1 * win(c, m as isize - p as isize);
                    }
                }
                assert!(err <= bound, "ear {ear} block {m}: error {err:e} over bound {bound:e}");
            }
        }
    }

    /// HRIRs an order-3 bus represents exactly (`h_d = sum_n Y_n(d) H_n` per ear, built
    /// from random 32-tap channel filters with the hand-written SN3D table) are recovered
    /// by the unregularized design at every bin: least squares below the cutoff, and above
    /// it MagLS keeps that fit (its phase step returns the exact target). So every decoded
    /// ILD matches, both ILD corrections change nothing (weights and gains stay at 0 dB
    /// up to rounding), and the corrected designs equal the plain one to rounding
    /// (`1e-9` of the largest tap leaves orders of margin on 240 spread directions).
    #[test]
    fn binaural_ild_correction_keeps_representable_set() {
        use thermite_audio::spatial::binaural::{HrirSet, IldCorrection, MagLs, magls};
        let (dirs, taps, rate) = (sphere(240), 64usize, 48_000.0);
        let filters: Vec<Vec<f64>> = (0..32).map(|k| noise(32, 60 + k as u64)).collect();
        let mut ears = [vec![0.0; dirs.len() * taps], vec![0.0; dirs.len() * taps]];
        for (d, dir) in dirs.iter().enumerate() {
            let y = sn3d_reference(*dir);
            for (e, ear) in ears.iter_mut().enumerate() {
                for n in 0..16 {
                    for (t, v) in filters[e * 16 + n].iter().enumerate() {
                        ear[d * taps + t] += y[n] * v;
                    }
                }
            }
        }
        let [left, right] = ears;
        let set = HrirSet {
            directions: dirs,
            left,
            right,
            taps,
            sample_rate: rate,
        };
        let plain = MagLs {
            regularization: 0.0,
            ild_passes: 0,
            ..MagLs::new(64)
        };
        let design = |params: &MagLs| magls::<P4, 3, 16>(&set.as_hrirs(), params, &mut RealFft::<f64>::new(128));
        let want = design(&plain);
        let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for correction in [IldCorrection::Weight, IldCorrection::Target] {
            let got = design(&MagLs {
                ild_passes: 2,
                ild_correction: correction,
                ..plain
            });
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 1e-9 * scale, "{correction:?} tap {i}: {g} vs {w}");
            }
        }
    }

    /// HRIRs built as a known minimum-phase filter after a known integer delay: `g[n] =
    /// a^n` for `n < 40` (zeros of `1 - a^40 z^-40` at radius `a < 1`, so minimum phase)
    /// delayed by `D` samples. `DirectHrtf` must return `g` and `D`. The cepstrum of `g`
    /// decays like `a^n`, so with a 1024-point transform its aliasing (`a^512`) is far
    /// below f64 rounding, and the magnitude never nears the 100 dB floor (`|G| >= 0.55`
    /// against a peak of 5). The cross-correlation of the delayed `g` with `g` is its
    /// autocorrelation shifted by `D`, symmetric about the peak, so the parabolic
    /// refinement adds nothing. Tolerances `1e-9` (filters) and `1e-6` (delays) sit far
    /// above transform rounding. At a measured direction `lookup` returns exactly that
    /// direction's data.
    #[test]
    fn direct_hrtf_splits_minimum_phase_and_delay() {
        use thermite_audio::spatial::binaural::HrirSet;
        use thermite_audio::spatial::direct::DirectHrtf;
        let (dirs, taps, len) = (sphere(12), 64usize, 64usize);
        let shape = |d: usize, e: usize| -> (f64, usize) { (0.5 + 0.025 * d as f64 + 0.05 * e as f64, 3 + d + 5 * e) };
        let mut ears = [vec![0.0; dirs.len() * taps], vec![0.0; dirs.len() * taps]];
        for d in 0..dirs.len() {
            for (e, ear) in ears.iter_mut().enumerate() {
                let (a, delay) = shape(d, e);
                for n in 0..40 {
                    ear[d * taps + delay + n] = a.powi(n as i32);
                }
            }
        }
        let [left, right] = ears;
        let set = HrirSet {
            directions: dirs.clone(),
            left,
            right,
            taps,
            sample_rate: 48_000.0,
        };
        let direct = DirectHrtf::new(&set.as_hrirs(), len, &mut RealFft::<f64>::new(1024));
        for d in 0..dirs.len() {
            for e in 0..2 {
                let (a, delay) = shape(d, e);
                assert!(
                    (direct.delays[d][e] - delay as f64).abs() < 1e-6,
                    "dir {d} ear {e}: delay {} vs {delay}",
                    direct.delays[d][e]
                );
                for n in 0..len {
                    let want = if n < 40 { a.powi(n as i32) } else { 0.0 };
                    let got = direct.filters[(d * 2 + e) * len + n];
                    assert!((got - want).abs() < 1e-9, "dir {d} ear {e} tap {n}: {got} vs {want}");
                }
            }
            let (mut l, mut r) = (vec![0.0; len], vec![0.0; len]);
            let delays = direct.lookup(dirs[d], &mut l, &mut r);
            assert_eq!(delays, direct.delays[d]);
            assert_eq!(&l[..], &direct.filters[d * 2 * len..][..len]);
            assert_eq!(&r[..], &direct.filters[(d * 2 + 1) * len..][..len]);
        }
    }

    /// The equal-area octahedral map. Round trip: `square_to_sphere(sphere_to_square(d))
    /// = d` for unit `d` (f64; both directions are closed forms, `1e-12`). Equal area:
    /// the Jacobian `|dp/du x dp/dv|` is `4 pi` (sphere area over the unit square's)
    /// everywhere off the fold lines, checked by central differences (`h = 1e-5`, error
    /// `O(h^2)` times the map's curvature, so `1e-5` relative is generous), at points at
    /// least `1e-3` from the folds (`u' = 0`, `v' = 0`, `|u'| + |v'| = 1`).
    #[test]
    fn equal_area_octahedral_map() {
        use thermite_audio::spatial::direct::{equal_area_sphere_to_square, equal_area_square_to_sphere};
        for d in sphere(500) {
            let (u, v) = equal_area_sphere_to_square(d);
            assert!(
                (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v),
                "{d:?} -> ({u}, {v})"
            );
            let p = equal_area_square_to_sphere(u, v);
            for i in 0..3 {
                assert!((p[i] - d[i]).abs() < 1e-12, "{d:?} -> ({u}, {v}) -> {p:?}");
            }
        }
        let h = 1e-5;
        let (a, b) = (noise(400, 500), noise(400, 501));
        for (&a, &b) in a.iter().zip(&b) {
            let (u, v) = (0.5 * (a + 1.0), 0.5 * (b + 1.0));
            let (us, vs) = (2.0 * u - 1.0, 2.0 * v - 1.0);
            if us.abs().min(vs.abs()).min((1.0 - us.abs() - vs.abs()).abs()) < 1e-3
                || u < 1e-3
                || v < 1e-3
                || u > 1.0 - 1e-3
                || v > 1.0 - 1e-3
            {
                continue;
            }
            let diff = |du: f64, dv: f64| {
                let (p, q) = (
                    equal_area_square_to_sphere(u + du, v + dv),
                    equal_area_square_to_sphere(u - du, v - dv),
                );
                [0, 1, 2].map(|i| (p[i] - q[i]) / (2.0 * h))
            };
            let (pu, pv) = (diff(h, 0.0), diff(0.0, h));
            let cross = [
                pu[1] * pv[2] - pu[2] * pv[1],
                pu[2] * pv[0] - pu[0] * pv[2],
                pu[0] * pv[1] - pu[1] * pv[0],
            ];
            let area = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
            let want = 4.0 * std::f64::consts::PI;
            assert!(
                (area - want).abs() < 1e-5 * want,
                "Jacobian at ({u}, {v}): {area} vs {want}"
            );
        }
    }

    /// `HorizonWarp` with ratio 1.5: the round trip is exact (`1e-12`), and the map's
    /// Jacobian is `4 pi / g'(z)` with `g'(z) = a cos(a z) / sin a`, `a = acos(1 / 1.5)`:
    /// the warp `z' = g(z)` keeps azimuth and stretches height by `g'`, so a square area
    /// `dA'` (equal-area in `z'`) covers sphere area `dA' / g'(z)`. Hence the density at
    /// the horizon is `g'(0) / g'(1) = 1 / cos a = 1.5` times the poles'. Checked by
    /// central differences as in `equal_area_octahedral_map`.
    #[test]
    fn horizon_warp_density() {
        use thermite_audio::spatial::direct::HorizonWarp;
        let warp = HorizonWarp::new(1.5f64);
        for d in sphere(500) {
            let (u, v) = warp.sphere_to_square(d);
            let p = warp.square_to_sphere(u, v);
            for i in 0..3 {
                assert!((p[i] - d[i]).abs() < 1e-12, "{d:?} -> ({u}, {v}) -> {p:?}");
            }
        }
        let a = (1.0f64 / 1.5).acos();
        let h = 1e-5;
        let (xs, ys) = (noise(400, 510), noise(400, 511));
        for (&x, &y) in xs.iter().zip(&ys) {
            let (u, v) = (0.5 * (x + 1.0), 0.5 * (y + 1.0));
            let (us, vs) = (2.0 * u - 1.0, 2.0 * v - 1.0);
            if us.abs().min(vs.abs()).min((1.0 - us.abs() - vs.abs()).abs()) < 1e-3
                || u < 1e-3
                || v < 1e-3
                || u > 1.0 - 1e-3
                || v > 1.0 - 1e-3
            {
                continue;
            }
            let diff = |du: f64, dv: f64| {
                let (p, q) = (
                    warp.square_to_sphere(u + du, v + dv),
                    warp.square_to_sphere(u - du, v - dv),
                );
                [0, 1, 2].map(|i| (p[i] - q[i]) / (2.0 * h))
            };
            let (pu, pv) = (diff(h, 0.0), diff(0.0, h));
            let cross = [
                pu[1] * pv[2] - pu[2] * pv[1],
                pu[2] * pv[0] - pu[0] * pv[2],
                pu[0] * pv[1] - pu[1] * pv[0],
            ];
            let area = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
            let z = warp.square_to_sphere(u, v)[2];
            let want = 4.0 * std::f64::consts::PI / (a * (a * z).cos() / a.sin());
            assert!(
                (area - want).abs() < 1e-5 * want,
                "Jacobian at ({u}, {v}): {area} vs {want}"
            );
        }
    }

    /// `DirectGrid` is bilinear interpolation, on the octahedral map, of
    /// `DirectHrtf::lookup` sampled at cell centres:
    /// - at a cell centre it returns that sample.
    /// - at a cell corner shared by four cells, the mean of the four samples.
    /// - on the square's edge `u = 0` at the height of cell `(0, j)`'s centre, the mean of
    ///   samples `(0, j)` and `(0, n - 1 - j)`: the map continues mirrored there, so those
    ///   two cells straddle the seam (likewise `v = 0` with `(i, 0)` and `(n - 1 - i, 0)`).
    ///
    /// The grid stores f32, and the f32 direction-to-square map is off by a few ulps of 1
    /// (cell fractions off by `n` times that, `n = 7` at a 30 degree step), so values up
    /// to 1 match the f64 expectations within `1e-5`. Set: the minimum-phase test's `a^n`
    /// filters at 40 spread directions.
    #[test]
    fn direct_grid_is_bilinear_in_lookup() {
        use thermite_audio::spatial::binaural::HrirSet;
        use thermite_audio::spatial::direct::{DirectHrtf, HorizonWarp};
        let (dirs, taps, len) = (sphere(40), 64usize, 32usize);
        let mut ears = [vec![0.0; dirs.len() * taps], vec![0.0; dirs.len() * taps]];
        for d in 0..dirs.len() {
            for (e, ear) in ears.iter_mut().enumerate() {
                let a = 0.4 + 0.01 * d as f64 + 0.05 * e as f64;
                for n in 0..30 {
                    ear[d * taps + 2 + d % 7 + 3 * e + n] = a.powi(n as i32);
                }
            }
        }
        let [left, right] = ears;
        let set = HrirSet {
            directions: dirs,
            left,
            right,
            taps,
            sample_rate: 48_000.0,
        };
        let direct = DirectHrtf::new(&set.as_hrirs(), len, &mut RealFft::<f64>::new(512));
        for ratio in [1.0, 1.5] {
            let grid = direct.gridded(30.0, ratio);
            let warp = HorizonWarp::new(ratio);
            let n = grid.size().expect("octahedral layout");
            assert_eq!(n, 7, "round(sqrt(4 pi) / 30 deg)");
            // A cell centre's sample, by the f64 lookup.
            let sample = |i: usize, j: usize| -> Vec<f64> {
                let (mut l, mut r) = (vec![0.0; len], vec![0.0; len]);
                let d = warp.square_to_sphere((i as f64 + 0.5) / n as f64, (j as f64 + 0.5) / n as f64);
                let tau = direct.lookup(d, &mut l, &mut r);
                l.into_iter().chain(r).chain(tau).collect()
            };
            let mean = |cells: &[(usize, usize)]| -> Vec<f64> {
                let mut m = vec![0.0; 2 * len + 2];
                for &(i, j) in cells {
                    for (a, b) in m.iter_mut().zip(sample(i, j)) {
                        *a += b / cells.len() as f64;
                    }
                }
                m
            };
            let check = |u: f64, v: f64, want: Vec<f64>, what: &str| {
                let d = warp.square_to_sphere(u, v).map(|c| c as f32);
                let (mut l, mut r) = (vec![0.0f32; len], vec![0.0f32; len]);
                let tau = grid.lookup(d, &mut l, &mut r);
                let got: Vec<f32> = l.into_iter().chain(r).chain(tau).collect();
                for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!((*g as f64 - w).abs() < 1e-5, "{what} value {k}: {g} vs {w}");
                }
            };
            let c = |i: usize| (i as f64 + 0.5) / n as f64;
            for (i, j) in [(0, 0), (3, 3), (5, 1), (6, 4)] {
                check(c(i), c(j), sample(i, j), &format!("centre ({i}, {j})"));
            }
            for (i, j) in [(1, 1), (3, 5), (5, 2)] {
                let (u, v) = (i as f64 / n as f64, j as f64 / n as f64);
                check(
                    u,
                    v,
                    mean(&[(i - 1, j - 1), (i, j - 1), (i - 1, j), (i, j)]),
                    &format!("corner ({i}, {j})"),
                );
            }
            for j in [1, 2, 5] {
                check(
                    0.0,
                    c(j),
                    mean(&[(0, j), (0, n - 1 - j)]),
                    &format!("seam u = 0, row {j}"),
                );
                check(
                    c(j),
                    0.0,
                    mean(&[(j, 0), (n - 1 - j, 0)]),
                    &format!("seam v = 0, column {j}"),
                );
            }
        }
    }

    /// The ring layout: `measured_rows` recovers a ring-measured set's rows (and refuses a
    /// scattered one), and `gridded_rows` interpolates linearly in azimuth along each row
    /// (wrapping past 360) and linearly in elevation between the two rows around the
    /// direction, with a one-sample row added at each unmeasured pole:
    /// - at a row's sample, that sample.
    /// - half way between two samples of a row, their mean (incl. across the wrap).
    /// - half way in elevation between two rows, the mean of the rows' values there.
    ///
    /// Samples are `DirectHrtf::lookup` (f64) at the row directions. Tolerance `1e-5`
    /// as in `direct_grid_is_bilinear_in_lookup`: the f32 angles are off by a few ulps,
    /// which moves weights by about `1e-6` on values below 1.
    #[test]
    fn direct_grid_rings_interpolate_along_rows() {
        use thermite_audio::spatial::binaural::HrirSet;
        use thermite_audio::spatial::direct::{DirectHrtf, GridRow};
        let rad = std::f64::consts::PI / 180.0;
        let at = |el: f64, az: f64| {
            [
                (el * rad).cos() * (az * rad).cos(),
                (el * rad).cos() * (az * rad).sin(),
                (el * rad).sin(),
            ]
        };
        let (taps, len) = (64usize, 32usize);
        let set_of = |dirs: Vec<[f64; 3]>| {
            let mut ears = [vec![0.0; dirs.len() * taps], vec![0.0; dirs.len() * taps]];
            for d in 0..dirs.len() {
                for (e, ear) in ears.iter_mut().enumerate() {
                    let a = 0.4 + 0.01 * d as f64 + 0.05 * e as f64;
                    for n in 0..30 {
                        ear[d * taps + 2 + d % 7 + 3 * e + n] = a.powi(n as i32);
                    }
                }
            }
            let [left, right] = ears;
            HrirSet {
                directions: dirs,
                left,
                right,
                taps,
                sample_rate: 48_000.0,
            }
        };
        let rows = [(-50.0, 5, 10.0), (0.0, 8, 0.0), (40.0, 6, 40.0)];
        let mut dirs = Vec::new();
        for &(el, count, az0) in &rows {
            for k in 0..count {
                dirs.push(at(el, az0 + k as f64 * 360.0 / count as f64));
            }
        }
        let direct = DirectHrtf::new(&set_of(dirs).as_hrirs(), len, &mut RealFft::<f64>::new(512));
        let found = direct.measured_rows(0.01).expect("ring-measured set");
        assert_eq!(found.len(), 3);
        for (f, &(el, count, az0)) in found.iter().zip(&rows) {
            assert!(
                (f.elevation - el).abs() < 1e-9 && f.count == count && (f.azimuth - az0).abs() < 1e-9,
                "row {f:?}"
            );
        }
        let scattered = DirectHrtf::new(&set_of(sphere(40)).as_hrirs(), len, &mut RealFft::<f64>::new(512));
        assert!(scattered.measured_rows(0.01).is_none(), "scattered set has no rows");

        let rows: Vec<GridRow> = found;
        let grid = direct.gridded_rows(&rows);
        assert_eq!(
            (grid.size(), grid.samples()),
            (None, 5 + 8 + 6 + 2),
            "rows plus two poles"
        );
        let sample = |el: f64, az: f64| -> Vec<f64> {
            let (mut l, mut r) = (vec![0.0; len], vec![0.0; len]);
            let tau = direct.lookup(at(el, az), &mut l, &mut r);
            l.into_iter().chain(r).chain(tau).collect()
        };
        let mix = |parts: &[(f64, Vec<f64>)]| -> Vec<f64> {
            let mut m = vec![0.0; 2 * len + 2];
            for (w, v) in parts {
                for (a, b) in m.iter_mut().zip(v) {
                    *a += w * b;
                }
            }
            m
        };
        let check = |el: f64, az: f64, want: Vec<f64>, what: &str| {
            let (mut l, mut r) = (vec![0.0f32; len], vec![0.0f32; len]);
            let tau = grid.lookup(at(el, az).map(|c| c as f32), &mut l, &mut r);
            let got: Vec<f32> = l.into_iter().chain(r).chain(tau).collect();
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((*g as f64 - w).abs() < 1e-5, "{what} value {k}: {g} vs {w}");
            }
        };
        check(0.0, 135.0, sample(0.0, 135.0), "row sample");
        check(-50.0, 154.0, sample(-50.0, 154.0), "row sample, offset row");
        check(
            0.0,
            337.5,
            mix(&[(0.5, sample(0.0, 315.0)), (0.5, sample(0.0, 0.0))]),
            "mid-azimuth across the wrap",
        );
        check(
            20.0,
            0.0,
            // Azimuth 0 is a third of the way from 340 to 40 on the upper row.
            mix(&[
                (0.5, sample(0.0, 0.0)),
                (0.5 * 2.0 / 3.0, sample(40.0, 340.0)),
                (0.5 / 3.0, sample(40.0, 40.0)),
            ]),
            "mid-elevation",
        );
        check(
            65.0,
            100.0,
            mix(&[(0.5, sample(40.0, 100.0)), (0.5, sample(90.0, 0.0))]),
            "toward the added pole",
        );
    }

    /// `DirectBank` against direct f64 sums. Each lane (source) gets its own 16-tap
    /// filters and integer delays per ear. At an integer delay the cubic interpolation
    /// returns the stored sample exactly, so after a silent block (which completes the
    /// ramp from the initial silent filters) each ear is `sum_lanes sum_k h[k] x[t - D -
    /// k]`. Then new filters crossfade in over one block: `y_old + t (y_new - y_old)`,
    /// `t = (s + 1) / T`. Sums of at most 512 products of values below 1: `1e-12`
    /// absolute is far above f64 rounding. Lengths 32 and 64 run the constant-length
    /// kernels, 16 and 20 the runtime one. Frame counts that are not multiples of the
    /// tiles (8 steady, 4 crossfading) exercise the single-frame tail.
    ///
    /// `Crossfade::Tile` blends the filters instead, once per 8-frame tile at the tile's
    /// mid-point weight `s = (8 m + 4.5) / T` for tile `m` (frames past the last whole tile
    /// at their own `(t + 1) / T`). By linearity of the dot product in the filter, frame
    /// `t` is then `y_old + s (y_new - y_old)` with that stepped `s`.
    #[test]
    fn direct_bank_matches_direct_sums() {
        use thermite_audio::spatial::direct::Crossfade;
        for (len, frames) in [(16, 48), (20, 29), (32, 37), (64, 45)] {
            direct_bank_check(len, frames, Crossfade::Sample);
            direct_bank_check(len, frames, Crossfade::Tile);
        }
    }

    fn direct_bank_check(len: usize, frames: usize, crossfade: thermite_audio::spatial::direct::Crossfade) {
        use thermite_audio::spatial::direct::{Crossfade, DirectBank};
        let lanes = 4usize;
        let mut bank = DirectBank::<P4>::new(len, 32);
        bank.crossfade = crossfade;
        let whole = frames / 8 * 8;
        let weight = |t: usize| -> f64 {
            match crossfade {
                Crossfade::Tile if t < whole => ((t / 8 * 8) as f64 + 4.5) / frames as f64,
                _ => (t + 1) as f64 / frames as f64,
            }
            .min(1.0)
        };
        let mut buf = vec![0.0; bank.buffer_len()];
        let delay = |lane: usize, ear: usize| (5 + lane + 4 * ear) as f64;
        let filters = |seed: u64| -> Vec<Vec<f64>> { (0..2 * lanes).map(|k| noise(len, seed + k as u64)).collect() };
        let (h1, h2) = (filters(100), filters(200));
        for lane in 0..lanes {
            bank.set(
                &mut buf,
                lane,
                &h1[2 * lane],
                &h1[2 * lane + 1],
                [delay(lane, 0), delay(lane, 1)],
            );
        }
        let mut out = vec![0.0; 2 * frames];
        bank.process(&mut buf, &vec![0.0; frames * lanes], &mut out);
        assert!(out.iter().all(|&v| v == 0.0));

        let x: Vec<Vec<f64>> = (0..lanes).map(|lane| noise(3 * frames, 300 + lane as u64)).collect();
        let reference = |h: &[Vec<f64>], block: usize, t: usize, ear: usize| -> f64 {
            let mut y = 0.0;
            for lane in 0..lanes {
                let now = (block * frames + t) as isize - delay(lane, ear) as isize;
                for k in 0..len {
                    let at = now - k as isize;
                    if at >= 0 {
                        y += h[2 * lane + ear][k] * x[lane][at as usize];
                    }
                }
            }
            y
        };
        // Block 0 steady on h1, block 1 crossfades to h2, block 2 steady on h2.
        for block in 0..3 {
            if block == 1 {
                for lane in 0..lanes {
                    bank.set(
                        &mut buf,
                        lane,
                        &h2[2 * lane],
                        &h2[2 * lane + 1],
                        [delay(lane, 0), delay(lane, 1)],
                    );
                }
            }
            let input: Vec<f64> = (0..frames)
                .flat_map(|t| (0..lanes).map(move |lane| (t, lane)))
                .map(|(t, lane)| x[lane][block * frames + t])
                .collect();
            let mut out = vec![0.0; 2 * frames];
            bank.process(&mut buf, &input, &mut out);
            for t in 0..frames {
                for ear in 0..2 {
                    let old = reference(&h1, block, t, ear);
                    let want = match block {
                        0 => old,
                        1 => old + weight(t) * (reference(&h2, block, t, ear) - old),
                        _ => reference(&h2, block, t, ear),
                    };
                    assert!(
                        (out[2 * t + ear] - want).abs() < 1e-12,
                        "{crossfade:?} len {len} block {block} frame {t} ear {ear}: {} vs {want}",
                        out[2 * t + ear]
                    );
                }
            }
        }
    }

    /// A bank whose filters did not change runs one filter per ear, and a bank given the same
    /// filters again crossfades old and new. With `y_old == y_new` the crossfade
    /// `(y_new - y_old) t + y_old = 0 t + y_old` is exactly `y_old`, and both paths sum
    /// each frame's products in the same order, so the outputs agree bit for bit, also
    /// across the tile tails (37 frames) and for the runtime (20) and constant (64)
    /// lengths.
    #[test]
    fn direct_bank_unchanged_filters_match_crossfade_bitwise() {
        use thermite_audio::spatial::direct::DirectBank;
        let (lanes, frames) = (4usize, 37usize);
        for len in [20usize, 64] {
            let mut a = DirectBank::<P4>::new(len, 32);
            let mut b = DirectBank::<P4>::new(len, 32);
            let (mut buf_a, mut buf_b) = (vec![0.0; a.buffer_len()], vec![0.0; b.buffer_len()]);
            let h: Vec<Vec<f64>> = (0..2 * lanes).map(|k| noise(len, 500 + k as u64)).collect();
            let delays = |lane: usize| [3.25 + lane as f64, 7.5 + 0.5 * lane as f64];
            let set = |bank: &mut DirectBank<P4>, buf: &mut [f64]| {
                for lane in 0..lanes {
                    bank.set(buf, lane, &h[2 * lane], &h[2 * lane + 1], delays(lane));
                }
            };
            set(&mut a, &mut buf_a);
            set(&mut b, &mut buf_b);
            for block in 0..3 {
                if block == 1 {
                    set(&mut b, &mut buf_b);
                }
                let input = noise(frames * lanes, 600 + block);
                let (mut out_a, mut out_b) = (vec![0.0; 2 * frames], vec![0.0; 2 * frames]);
                a.process(&mut buf_a, &input, &mut out_a);
                b.process(&mut buf_b, &input, &mut out_b);
                for (k, (x, y)) in out_a.iter().zip(&out_b).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "len {len} block {block} sample {k}: {x} vs {y}"
                    );
                }
            }
        }
    }

    /// Per-ear shelves run on each lane's delayed signal before its filter: after a
    /// silent block (filters and shelves ramp in while every state stays zero), each ear
    /// is `sum_lanes sum_k h[k] u[t - k]` with `u[n] = b0 d[n] + b1 d[n - 1] + p u[n - 1]`
    /// and `d[n] = x[n - D]` (integer delays, exact interpolation).
    #[test]
    fn direct_bank_shelves_filter_each_ear() {
        use thermite_audio::spatial::direct::DirectBank;
        use thermite_audio::spatial::near::Shelf;
        let (lanes, frames) = (4usize, 41usize);
        for len in [16usize, 32] {
            let mut bank = DirectBank::<P4>::new(len, 32);
            let mut buf = vec![0.0; bank.buffer_len()];
            let h: Vec<Vec<f64>> = (0..2 * lanes).map(|k| noise(len, 700 + k as u64)).collect();
            let delay = |lane: usize, ear: usize| (4 + lane + 3 * ear) as f64;
            let shelf = |lane: usize, ear: usize| Shelf {
                b0: 0.6 + 0.1 * lane as f64,
                b1: -0.2 + 0.05 * ear as f64,
                p: 0.5 - 0.2 * ear as f64,
            };
            for lane in 0..lanes {
                bank.set(
                    &mut buf,
                    lane,
                    &h[2 * lane],
                    &h[2 * lane + 1],
                    [delay(lane, 0), delay(lane, 1)],
                );
                bank.set_shelves(lane, [shelf(lane, 0), shelf(lane, 1)]);
            }
            let mut out = vec![0.0; 2 * frames];
            bank.process(&mut buf, &vec![0.0; frames * lanes], &mut out);
            let x: Vec<Vec<f64>> = (0..lanes).map(|lane| noise(frames, 800 + lane as u64)).collect();
            let input: Vec<f64> = (0..frames)
                .flat_map(|t| (0..lanes).map(move |lane| (t, lane)))
                .map(|(t, lane)| x[lane][t])
                .collect();
            let mut out = vec![0.0; 2 * frames];
            bank.process(&mut buf, &input, &mut out);
            for ear in 0..2 {
                let mut want = vec![0.0; frames];
                for lane in 0..lanes {
                    let s = shelf(lane, ear);
                    let d = |n: isize| {
                        if n >= 0 && (n as usize) < frames {
                            x[lane][n as usize]
                        } else {
                            0.0
                        }
                    };
                    let mut u = vec![0.0; frames];
                    let mut prev = 0.0;
                    for n in 0..frames {
                        let m = n as isize - delay(lane, ear) as isize;
                        u[n] = s.b0 * d(m) + s.b1 * d(m - 1) + s.p * prev;
                        prev = u[n];
                    }
                    for n in 0..frames {
                        for k in 0..len.min(n + 1) {
                            want[n] += h[2 * lane + ear][k] * u[n - k];
                        }
                    }
                }
                for n in 0..frames {
                    assert!(
                        (out[2 * n + ear] - want[n]).abs() < 1e-12,
                        "len {len} ear {ear} frame {n}: {} vs {}",
                        out[2 * n + ear],
                        want[n]
                    );
                }
            }
        }
    }

    /// Synthetic speakers: each ear's own speaker is a unit impulse at sample 3, the
    /// other speaker reaches it at half amplitude 12 samples later. Then ipsilateral
    /// power is 1 and contralateral 1/4 at every bin (smoothing a constant changes
    /// nothing), the measured lag is 12, and `ITF = 0.5 exp(-i w 12)`. With no
    /// regularization, gain limit, cap or fade, the canceller inverts `[[1, ITF], [ITF,
    /// 1]]` exactly: `direct + cross ITF = 1`, `direct ITF + cross = 0` per bin (`1e-12`,
    /// `|1 - ITF^2| >= 0.75` keeps it well conditioned). With the defaults, `|direct|`
    /// never exceeds the 10 dB limit.
    #[test]
    fn crosstalk_canceller_inverts_itf() {
        use thermite_audio::spatial::crosstalk::{CrosstalkParams, crosstalk_spectra};
        let (n, rate) = (1024, 48_000.0);
        let mut near = vec![0.0; 64];
        let mut far = vec![0.0; 64];
        near[3] = 1.0;
        far[15] = 0.5;
        let mut fft = RealFft::<f64>::new(n);
        let exact = CrosstalkParams {
            beta: 0.0,
            max_gain_db: 200.0,
            itf_max: 1.0,
            f_hi: 1e9,
        };
        let (spectra, tau) = crosstalk_spectra(&mut fft, [&near, &far], [&far, &near], rate, &exact);
        assert_eq!(tau, 12);
        for (k, (d, c)) in spectra.iter().enumerate() {
            let w = -2.0 * std::f64::consts::PI * k as f64 * 12.0 / n as f64;
            let (ir, ii) = (0.5 * w.cos(), 0.5 * w.sin());
            let (a_re, a_im) = (d.re + c.re * ir - c.im * ii, d.im + c.re * ii + c.im * ir);
            let (b_re, b_im) = (d.re * ir - d.im * ii + c.re, d.re * ii + d.im * ir + c.im);
            assert!(
                (a_re - 1.0).abs() < 1e-12 && a_im.abs() < 1e-12,
                "bin {k}: direct row {a_re} {a_im}"
            );
            assert!(
                b_re.abs() < 1e-12 && b_im.abs() < 1e-12,
                "bin {k}: cross row {b_re} {b_im}"
            );
        }
        let (spectra, _) = crosstalk_spectra(
            &mut fft,
            [&near, &far],
            [&far, &near],
            rate,
            &CrosstalkParams::default(),
        );
        let gmax = 10f64.powf(0.5);
        for (d, _) in &spectra {
            assert!((d.re * d.re + d.im * d.im).sqrt() <= gmax * (1.0 + 1e-12));
        }
    }

    /// RACE where its band weight is 1 (from half an octave above `f_lo` to half an
    /// octave below `f_hi`) inverts `[[1, z], [z, 1]]`, `z = gain exp(-i w tau)`. Where the
    /// weight is 0 (half an octave or more outside the band) it passes straight
    /// (`direct = 1`, `cross = 0`). Same synthetic speakers as above, so `tau = 12`.
    #[test]
    fn race_inverts_in_band_and_passes_outside() {
        use thermite_audio::spatial::crosstalk::race_spectra;
        let (n, rate, gain) = (1024, 48_000.0, 0.5);
        let mut near = vec![0.0; 64];
        let mut far = vec![0.0; 64];
        near[3] = 1.0;
        far[15] = 0.5;
        let mut fft = RealFft::<f64>::new(n);
        let (spectra, tau) = race_spectra(&mut fft, [&near, &far], rate, gain, 1000.0, 3000.0);
        assert_eq!(tau, 12);
        for (k, (d, c)) in spectra.iter().enumerate() {
            let f = k as f64 * rate / n as f64;
            if (f / 1000.0).log2() >= 0.5 && (3000.0 / f).log2() >= 0.5 {
                let w = -2.0 * std::f64::consts::PI * k as f64 * 12.0 / n as f64;
                let (zr, zi) = (gain * w.cos(), gain * w.sin());
                let (a_re, a_im) = (d.re + c.re * zr - c.im * zi, d.im + c.re * zi + c.im * zr);
                assert!(
                    (a_re - 1.0).abs() < 1e-12 && a_im.abs() < 1e-12,
                    "bin {k}: {a_re} {a_im}"
                );
            } else if f > 0.0 && ((f / 1000.0).log2() <= -0.5 || (3000.0 / f).log2() <= -0.5) {
                assert!(
                    (d.re - 1.0).abs() < 1e-12 && d.im.abs() < 1e-12 && c.re.abs() < 1e-12 && c.im.abs() < 1e-12,
                    "bin {k}"
                );
            }
        }
    }

    /// `canceller_firs` of a pass-through (`direct = 1`, `cross = 0` at every bin) is
    /// an impulse at the modelling delay `n / 2`, scaled by the Hann window there
    /// (`0.5 - 0.5 cos(pi n / (n - 1))`), and zero elsewhere (to rounding: `1e-12`).
    #[test]
    fn canceller_firs_delay_and_window() {
        use thermite_audio::spatial::crosstalk::{Cx, canceller_firs};
        let n = 256;
        let one = Cx { re: 1.0, im: 0.0 };
        let zero = Cx { re: 0.0, im: 0.0 };
        let spectra = vec![(one, zero); n / 2 + 1];
        let [direct, cross] = canceller_firs(&mut RealFft::<f64>::new(n), &spectra);
        let peak = 0.5 - 0.5 * (std::f64::consts::PI * n as f64 / (n - 1) as f64).cos();
        for t in 0..n {
            let want = if t == n / 2 { peak } else { 0.0 };
            assert!(
                (direct[t] - want).abs() < 1e-12 && cross[t].abs() < 1e-12,
                "tap {t}: {} {}",
                direct[t],
                cross[t]
            );
        }
    }
}

mod near {
    use super::*;
    use thermite_audio::spatial::near::{
        NearField, NearPath, Shelf, resonance_gain, resonance_pan, sphere_dc, sphere_response,
    };

    type D4 = thermite::backend::scalar::f64x4;

    fn db(h: (f64, f64)) -> f64 {
        10.0 * (h.0 * h.0 + h.1 * h.1).log10()
    }

    /// The DC series `sum_m (2m + 1) / (m + 1) P_m(c) x^m` (`x = 1 / rho`) in closed form
    /// from the Legendre generating function `sum_m x^m P_m(c) = 1 / R`, `R = sqrt(1 - 2 x c
    /// + x^2)`: `2 / R - (1 / x) int_0^x dt / R(t) = 2 / R - ln((x - c + R) / (1 - c)) / x`.
    #[test]
    fn sphere_dc_matches_generating_function() {
        for rho in [1.2f64, 2.0, 5.0, 13.7] {
            for c in [-1.0f64, -0.5, 0.0, 0.3, 0.9] {
                let x = 1.0 / rho;
                let r = (1.0 - 2.0 * x * c + x * x).sqrt();
                let want = 2.0 / r - ((x - c + r) / (1.0 - c)).ln() / x;
                let got = sphere_dc(rho, c);
                assert!(
                    (got - want).abs() < 1e-12 * want.abs().max(1.0),
                    "rho {rho} c {c}: {got} vs {want}"
                );
            }
        }
    }

    /// As `mu -> 0` each Hankel ratio tends to its small-argument form, so the response
    /// tends to the real DC series. The first correction is `O(mu)` in phase and
    /// `O(mu^2)` in magnitude, below `1e-6` at `mu = 1e-4`.
    #[test]
    fn sphere_response_low_frequency_limit() {
        for rho in [1.3, 3.0, 10.0] {
            for c in [-1.0, 0.0, 0.7, 1.0] {
                let h = sphere_response(rho, 1e-4, c);
                let mag = (h.0 * h.0 + h.1 * h.1).sqrt();
                let dc = sphere_dc(rho, c);
                assert!((mag - dc).abs() < 1e-6 * dc, "rho {rho} c {c}: {mag} vs {dc}");
            }
        }
    }

    /// The same series from the Hankel functions themselves, `h_m(x) = j_m + i y_m` by
    /// the upward recurrence `h_{m+1} = (2m + 1) / x h_m - h_{m-1}` from `h_0 = -i e^{ix}
    /// / x`, `h_1 = -e^{ix} (x + i) / x^2`, and `h_m' = h_{m-1} - (m + 1) / x h_m`: at
    /// moderate arguments no scaling is needed, so this checks the ratio form's algebra.
    #[test]
    fn sphere_response_matches_direct_hankel_series() {
        type C = (f64, f64);
        let mul = |a: C, b: C| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
        let div = |a: C, b: C| {
            let d = b.0 * b.0 + b.1 * b.1;
            ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
        };
        let hankel = |x: f64, n: usize| -> Vec<C> {
            let e = (x.cos(), x.sin());
            let mut h = vec![mul(e, (0.0, -1.0 / x)), mul(e, (-1.0 / x, -1.0 / (x * x)))];
            for m in 1..n {
                let k = (2 * m + 1) as f64 / x;
                h.push((k * h[m].0 - h[m - 1].0, k * h[m].1 - h[m - 1].1));
            }
            h
        };
        for (rho, mu) in [(2.0, 3.0), (1.5, 1.0), (4.0, 6.0)] {
            for c in [-0.8, 0.0, 0.5, 1.0] {
                let n = 70;
                let (h1, h0) = (hankel(mu * rho, n + 1), hankel(mu, n + 1));
                let mut sum = (0.0, 0.0);
                let (mut p0, mut p1) = (1.0, c);
                for m in 0..n {
                    let p = if m == 0 { 1.0 } else { p1 };
                    let dh = if m == 0 {
                        (-h0[1].0, -h0[1].1)
                    } else {
                        (
                            h0[m - 1].0 - (m + 1) as f64 / mu * h0[m].0,
                            h0[m - 1].1 - (m + 1) as f64 / mu * h0[m].1,
                        )
                    };
                    let t = div(h1[m], dh);
                    let w = (2 * m + 1) as f64 * p;
                    sum = (sum.0 + w * t.0, sum.1 + w * t.1);
                    if m >= 1 {
                        let next = ((2 * m + 1) as f64 * c * p1 - m as f64 * p0) / (m + 1) as f64;
                        (p0, p1) = (p1, next);
                    }
                }
                let ph = (-(mu * rho)).sin_cos();
                let want = mul((ph.1, ph.0), sum);
                let want = (-rho / mu * want.0, -rho / mu * want.1);
                let got = sphere_response(rho, mu, c);
                let err = ((got.0 - want.0).powi(2) + (got.1 - want.1).powi(2)).sqrt();
                let mag = (want.0 * want.0 + want.1 * want.1).sqrt();
                assert!(err < 1e-10 * mag, "rho {rho} mu {mu} c {c}: {got:?} vs {want:?}");
            }
        }
    }

    /// The bilinear shelf has gain `g0` at DC (`z = 1`), `ginf` at Nyquist (`z = -1`), and
    /// at the prewarped corner the analog prototype's `|H(j wc)|^2 = (g0^2 + ginf^2) / 2`.
    #[test]
    fn shelf_from_gains_endpoints_and_corner() {
        let rate = 48000.0;
        for (g0, ginf, fc) in [(2.0f64, 0.5f64, 700.0f64), (0.3, 1.7, 3000.0), (1.0, 1.0, 100.0)] {
            let s = Shelf::from_gains(g0, ginf, fc, rate);
            assert!(((s.b0 + s.b1) / (1.0 - s.p) - g0).abs() < 1e-14);
            assert!(((s.b0 - s.b1) / (1.0 + s.p) - ginf).abs() < 1e-14);
            assert!((s.magnitude(0.0, rate) - g0).abs() < 1e-14);
            let corner = ((g0 * g0 + ginf * ginf) / 2.0f64).sqrt();
            assert!(
                (s.magnitude(fc, rate) - corner).abs() < 1e-12,
                "{} vs {corner}",
                s.magnitude(fc, rate)
            );
        }
    }

    fn model() -> NearField {
        NearField::new(48000.0, 0.0875, 1.2, 0.1, 343.0)
    }

    /// Distance of table row `i` (log-spaced from 0.1 to 1.2 m, 24 rows).
    fn row(i: usize) -> f64 {
        ((0.1f64).ln() + ((1.2f64).ln() - (0.1f64).ln()) * i as f64 / 23.0).exp()
    }

    /// At `r >= r_ref` the shelf is the identity exactly. Just inside, the ratio of the
    /// sphere responses is `1 + O(r_ref - r)`, so the shelf's response is within a tiny
    /// margin of 0 dB (continuity at the boundary). Its DC gain is the exact ratio of the
    /// DC series ([`sphere_dc`]) at the table's nodes, which hold `ln g0` per entry.
    #[test]
    fn near_field_identity_at_reference_and_continuous() {
        let nf = model();
        for c in [-1.0f64, -0.3, 0.0, 0.6, 1.0] {
            assert_eq!(nf.shelf(1.2, c), Shelf::IDENTITY);
            assert_eq!(nf.shelf(3.0, c), Shelf::IDENTITY);
            let s = nf.shelf(1.2 * (1.0 - 1e-7), c);
            for f in [0.0f64, 100.0, 1000.0, 5000.0, 20000.0] {
                let g = 20.0 * s.magnitude(f, 48000.0).log10();
                assert!(g.abs() < 1e-4, "c {c} f {f}: {g} dB");
            }
        }
        let a = 0.0875;
        for i in [0usize, 5, 13, 22] {
            let r = row(i);
            for deg in [0usize, 40, 90, 150, 180] {
                let c = (deg as f64).to_radians().cos();
                let s = nf.shelf(r, c);
                let want = sphere_dc(r / a, c) / sphere_dc(1.2 / a, c);
                let got = s.magnitude(0.0, 48000.0);
                assert!((got - want).abs() < 1e-9 * want, "r {r} deg {deg}: {got} vs {want}");
            }
        }
    }

    /// The shelf model must explain the distance variation function: at table nodes the
    /// fitted shelf is within 1 dB RMS of `|H(r)| / |H(r_ref)|` over 100 Hz..16 kHz (the
    /// fit's own points), the accuracy class the first-order model is used at.
    #[test]
    fn near_field_shelves_fit_the_sphere() {
        let nf = model();
        let (a, c_snd, rate) = (0.0875, 343.0, 48000.0);
        let mut worst = 0.0f64;
        for i in [0usize, 8, 16, 22] {
            let r = row(i);
            for deg in (0..=180).step_by(30) {
                let c = (deg as f64).to_radians().cos();
                let s = nf.shelf(r, c);
                let mut sq = 0.0;
                let n = 40;
                for k in 0..n {
                    let f = 100.0 * (160.0f64).powf(k as f64 / (n - 1) as f64);
                    let mu = std::f64::consts::TAU * f * a / c_snd;
                    let want = db(sphere_response(r / a, mu, c)) - db(sphere_response(1.2 / a, mu, c));
                    let got = 20.0 * s.magnitude(f, rate).log10();
                    sq += (got - want).powi(2);
                }
                let rms = (sq / n as f64).sqrt();
                worst = worst.max(rms);
                assert!(rms < 1.0, "r {r:.3} deg {deg}: {rms:.3} dB RMS");
            }
        }
        println!("worst shelf fit {worst:.3} dB RMS");
    }

    /// A source on the left axis: the left ear faces it (`c = 1`), the right ear is
    /// opposite (`c = -1`). The DC ratio `sum (2m+1)/(m+1) x^m` grows with `x = a / r`
    /// while the alternating `sum (2m+1)/(m+1) (-x)^m` shrinks (its derivative
    /// `-3/2 + 10/3 x - ...` is negative for small `x`), so the interaural level
    /// difference grows monotonically as the source approaches. The shelves must keep
    /// that at every frequency checked, and match the exact DC ILD at the table's nodes.
    #[test]
    fn near_field_ild_grows_as_lateral_source_approaches() {
        let nf = model();
        let a = 0.0875;
        let rate = 48000.0;
        for f in [0.0, 200.0, 500.0, 1000.0, 2000.0] {
            let mut prev = f64::NEG_INFINITY;
            for k in 0..=40 {
                let r = 1.2 * (0.12f64 / 1.2).powf(k as f64 / 40.0);
                let [l, rr] = nf.shelves(r, [0.0, 1.0, 0.0]);
                let ild = 20.0 * (l.magnitude(f, rate) / rr.magnitude(f, rate)).log10();
                assert!(ild >= prev - 1e-9, "f {f} r {r:.3}: ILD {ild:.4} < {prev:.4}");
                prev = ild;
            }
        }
        // Exact DC ILD at the table's distance nodes, where nothing is interpolated.
        for i in 0..23 {
            let r = row(i);
            let [l, rr] = nf.shelves(r, [0.0, 1.0, 0.0]);
            let ild = 20.0 * (l.magnitude(0.0, rate) / rr.magnitude(0.0, rate)).log10();
            let gl = sphere_dc(r / a, 1.0) / sphere_dc(1.2 / a, 1.0);
            let gr = sphere_dc(r / a, -1.0) / sphere_dc(1.2 / a, -1.0);
            let want = 20.0 * (gl / gr).log10();
            assert!((ild - want).abs() < 1e-8, "r {r:.3}: DC ILD {ild} vs {want}");
        }
    }

    /// `NearPath` against a transcription of Resonance Audio's processor: its crossover
    /// biquads (`ComputeDualBandBiquadCoefficients`: `k = tan(pi fc / fs)`, denominator
    /// `1, 2 (k^2 - 1) / (k + 1)^2, (k - 1)^2 / (k + 1)^2`, numerators `k^2 (1, 2, 1) / (k +
    /// 1)^2` and `(1, -2, 1) / (k + 1)^2`), output `HP(x) - 2 LP(x)`, times per-lane gains
    /// ramped linearly across the block, summed over lanes.
    #[test]
    fn near_path_matches_resonance_transcription() {
        let (rate, frames, lanes) = (48000.0, 64usize, 4usize);
        let k = (std::f64::consts::PI * 1000.0 / rate).tan();
        let den = (k + 1.0) * (k + 1.0);
        let a = [2.0 * (k * k - 1.0) / den, (k - 1.0) * (k - 1.0) / den];
        let lp = [k * k / den, 2.0 * k * k / den, k * k / den];
        let hp = [1.0 / den, -2.0 / den, 1.0 / den];
        let biquad = |b: [f64; 3], x: &[f64]| -> Vec<f64> {
            let mut y = vec![0.0; x.len()];
            for n in 0..x.len() {
                let xm = |d: usize| if n >= d { x[n - d] } else { 0.0 };
                let y1 = if n >= 1 { y[n - 1] } else { 0.0 };
                let y2 = if n >= 2 { y[n - 2] } else { 0.0 };
                y[n] = b[0] * xm(0) + b[1] * xm(1) + b[2] * xm(2) - a[0] * y1 - a[1] * y2;
            }
            y
        };
        let x: Vec<Vec<f64>> = (0..lanes).map(|lane| noise(2 * frames, 900 + lane as u64)).collect();
        let shelf: Vec<Vec<f64>> = x
            .iter()
            .map(|x| {
                biquad(hp, x)
                    .iter()
                    .zip(biquad(lp, x))
                    .map(|(h, l)| h - 2.0 * l)
                    .collect()
            })
            .collect();
        let mut path = NearPath::<D4>::new(rate);
        let g1 = [[0.5, 1.0, 0.0, 0.25], [0.1, 0.0, 1.0, 0.75]];
        let g2 = [[0.2, 0.9, 0.3, 0.0], [0.6, 0.4, 0.2, 1.0]];
        let splat = |g: [[f64; 4]; 2]| [D4::from_slice(&g[0]), D4::from_slice(&g[1])];
        for block in 0..2 {
            path.set_gains(splat(if block == 0 { g1 } else { g2 }));
            let input: Vec<f64> = (0..frames)
                .flat_map(|t| (0..lanes).map(move |lane| (t, lane)))
                .map(|(t, lane)| x[lane][block * frames + t])
                .collect();
            let mut out = vec![0.0; 2 * frames];
            path.process(&input, &mut out);
            for t in 0..frames {
                let s = (t + 1) as f64 / frames as f64;
                for ear in 0..2 {
                    let mut want = 0.0;
                    for lane in 0..lanes {
                        let from = if block == 0 { 0.0 } else { g1[ear][lane] };
                        let to = if block == 0 { g1[ear][lane] } else { g2[ear][lane] };
                        want += (from + s * (to - from)) * shelf[lane][block * frames + t];
                    }
                    assert!(
                        (out[2 * t + ear] - want).abs() < 1e-12,
                        "block {block} frame {t} ear {ear}: {} vs {want}",
                        out[2 * t + ear]
                    );
                }
            }
        }
    }

    /// Resonance's gain `1 / max(r, 0.1) - 1` inside 1 m (0 outside) times `user / 9`, and
    /// its cardioid pan `(1 +- y) / 2`.
    #[test]
    fn resonance_gain_and_pan() {
        let g = resonance_gain(D4::from_slice(&[0.5, 0.05, 1.0, 2.0]), 4.5);
        let want = [0.5, 4.5, 0.0, 0.0];
        for i in 0..4 {
            assert!((g.extractv(i) - want[i]).abs() < 1e-15, "{i}: {}", g.extractv(i));
        }
        let [l, r] = resonance_pan(D4::from_slice(&[1.0, -1.0, 0.0, 0.5]));
        let want = [[1.0, 0.0, 0.5, 0.75], [0.0, 1.0, 0.5, 0.25]];
        for i in 0..4 {
            assert_eq!([l.extractv(i), r.extractv(i)], [want[0][i], want[1][i]]);
        }
    }
}

// ---- quality (objective metric regression tests) ----

/// Objective quality metrics of the spatial chain, computed from scratch against
/// measured or analytic references (each test defines its metric and cites its JND,
/// and the binaural metrics are those of `probes/binaural_diag`). Each bound is one of:
/// a perceptual JND, a derived physical or numerical bound, or a regression baseline
/// (the value measured on this code when the test was written, plus an explicit margin). Regression baselines guard against
/// silent degradation only. They are not physical truths, and an intended improvement
/// should lower them.
#[cfg(feature = "realfft")]
mod quality {
    use thermite::prelude::*;
    use thermite_dsp::conv::{FftBackend, RealFft};
    use thermite_audio::spatial::ambisonics::Encoder;
    use thermite_audio::spatial::binaural::{HrirSet, MagLs, area_weights, magls};
    use thermite_audio::spatial::direct::{DirectGrid, DirectHrtf};

    type D4 = thermite::backend::scalar::f64x4;
    const RATE: f64 = 48_000.0;
    /// Analysis transform length (bins 23.4 Hz apart).
    const SPEC: usize = 2048;
    /// Binaural decoder filter length.
    const LEN: usize = 512;

    fn db(x: f64) -> f64 {
        10.0 * x.log10()
    }

    /// Third-octave bands, centres 250 Hz to 16 kHz, as half-open bin ranges of `SPEC`.
    fn band_edges() -> Vec<(usize, usize)> {
        let bin = |f: f64| (f * SPEC as f64 / RATE).round() as usize;
        (0..19)
            .map(|q| {
                let c = 250.0 * 2f64.powf(q as f64 / 3.0);
                let lo = bin(c / 2f64.powf(1.0 / 6.0));
                (lo, bin(c * 2f64.powf(1.0 / 6.0)).max(lo + 1))
            })
            .collect()
    }

    /// Per direction, both ears' spectra and broadband energies.
    struct Ears {
        /// `[direction][ear]` as `(re, im)`.
        spec: Vec<[(Vec<f64>, Vec<f64>); 2]>,
        /// `[direction][ear]`.
        energy: Vec<[f64; 2]>,
    }

    /// Spectrum of `ir` (zero-padded to `SPEC`), delayed by `tau` samples as a phase ramp.
    fn spectrum(ir: &[f64], tau: f64, fft: &mut RealFft<f64>) -> (Vec<f64>, Vec<f64>) {
        let mut time = vec![0.0; SPEC];
        let n = ir.len().min(SPEC);
        time[..n].copy_from_slice(&ir[..n]);
        let (mut re, mut im) = (vec![0.0; SPEC / 2 + 1], vec![0.0; SPEC / 2 + 1]);
        fft.forward(&time, &mut re, &mut im);
        if tau != 0.0 {
            for k in 0..re.len() {
                let (s, c) = (-std::f64::consts::TAU * k as f64 * tau / SPEC as f64).sin_cos();
                (re[k], im[k]) = (re[k] * c - im[k] * s, re[k] * s + im[k] * c);
            }
        }
        (re, im)
    }

    /// `irs(direction, ear)` returns the response and its extra delay in samples.
    fn measure(count: usize, fft: &mut RealFft<f64>, mut irs: impl FnMut(usize, usize) -> (Vec<f64>, f64)) -> Ears {
        let mut spec = Vec::with_capacity(count);
        let mut energy = Vec::with_capacity(count);
        for d in 0..count {
            let ((l, tl), (r, tr)) = (irs(d, 0), irs(d, 1));
            energy.push([l.iter().map(|v| v * v).sum(), r.iter().map(|v| v * v).sum()]);
            spec.push([spectrum(&l, tl, fft), spectrum(&r, tr, fft)]);
        }
        Ears { spec, energy }
    }

    fn band_power(s: &(Vec<f64>, Vec<f64>), (a, b): (usize, usize)) -> f64 {
        (a..b).map(|k| s.0[k] * s.0[k] + s.1[k] * s.1[k]).sum::<f64>() / (b - a) as f64
    }

    /// ITD in microseconds per direction by MaxIACCe: the lag of the largest |interaural
    /// cross-correlation| after a 3 kHz low-pass, within +-1 ms, refined by a parabola
    /// through the peak, positive when the left ear leads.
    fn itds(e: &Ears, fft: &mut RealFft<f64>) -> Vec<f64> {
        let cut = (3000.0 * SPEC as f64 / RATE) as usize;
        let max_lag = (0.001 * RATE) as isize;
        let mut xc = vec![0.0; SPEC];
        e.spec
            .iter()
            .map(|[l, r]| {
                let (mut re, mut im) = (vec![0.0; SPEC / 2 + 1], vec![0.0; SPEC / 2 + 1]);
                for k in 0..cut {
                    re[k] = l.0[k] * r.0[k] + l.1[k] * r.1[k];
                    im[k] = l.1[k] * r.0[k] - l.0[k] * r.1[k];
                }
                fft.inverse(&re, &im, &mut xc);
                let at = |lag: isize| xc[lag.rem_euclid(SPEC as isize) as usize].abs();
                let best = (-max_lag..=max_lag)
                    .max_by(|&a, &b| at(a).total_cmp(&at(b)))
                    .expect("lags");
                let (y0, y1, y2) = (at(best - 1), at(best), at(best + 1));
                let den = y0 - 2.0 * y1 + y2;
                let frac = if den != 0.0 { 0.5 * (y0 - y2) / den } else { 0.0 };
                -(best as f64 + frac) / RATE * 1e6
            })
            .collect()
    }

    /// Diffuse-field interaural coherence per band: `|sum_d w_d L R^*| / sqrt(sum_d w_d
    /// |L|^2 sum_d w_d |R|^2)` over directions with area weights `w` and the band's bins.
    fn coherence(e: &Ears, w: &[f64], edges: &[(usize, usize)]) -> Vec<f64> {
        edges
            .iter()
            .map(|&(a, b)| {
                let (mut ll, mut rr, mut lr_re, mut lr_im) = (0.0, 0.0, 0.0, 0.0);
                for (d, [l, r]) in e.spec.iter().enumerate() {
                    for k in a..b {
                        ll += w[d] * (l.0[k] * l.0[k] + l.1[k] * l.1[k]);
                        rr += w[d] * (r.0[k] * r.0[k] + r.1[k] * r.1[k]);
                        lr_re += w[d] * (l.0[k] * r.0[k] + l.1[k] * r.1[k]);
                        lr_im += w[d] * (l.1[k] * r.0[k] - l.0[k] * r.1[k]);
                    }
                }
                (lr_re * lr_re + lr_im * lr_im).sqrt() / (ll * rr).sqrt()
            })
            .collect()
    }

    /// Mean |dB| third-octave level error (each ear) and per-band ILD error, decoded
    /// direction `i` against measured direction `eval[i]`.
    fn level_and_ild(meas: &Ears, dec: &Ears, eval: &[usize], edges: &[(usize, usize)]) -> (f64, f64) {
        let (mut level, mut ild, mut n) = (0.0, 0.0, 0usize);
        for (i, &d) in eval.iter().enumerate() {
            for &band in edges {
                let m = [band_power(&meas.spec[d][0], band), band_power(&meas.spec[d][1], band)];
                let g = [band_power(&dec.spec[i][0], band), band_power(&dec.spec[i][1], band)];
                level += db(g[0] / m[0]).abs() + db(g[1] / m[1]).abs();
                ild += (db(g[0] / g[1]) - db(m[0] / m[1])).abs();
                n += 1;
            }
        }
        (level / (2 * n) as f64, ild / n as f64)
    }

    /// SADIE II D1 as `binaural_decode` embeds it (1586 directions), resampled to 48 kHz
    /// (a no-op: it is stored at 48 kHz): `(azimuth, elevation)` in degrees and the set.
    fn sadie() -> (Vec<(f64, f64)>, HrirSet) {
        let hrtf =
            hrtf_pack::decode(include_bytes!("../examples/data/sadie_ii_d1_48k_merge127.hrtp")).expect("decode SADIE");
        let angles: Vec<(f64, f64)> = hrtf.directions().map(|(az, el)| (az as f64, el as f64)).collect();
        let ear = |e: usize| -> Vec<f64> { (0..hrtf.len()).flat_map(|m| hrtf.ir_f32(m, e).map(f64::from)).collect() };
        let set = HrirSet::from_spherical_degrees(&angles, ear(0), ear(1), hrtf.taps, hrtf.sample_rate as f64)
            .resampled_to(RATE);
        (angles, set)
    }

    /// Third-octave band powers (`band_edges`) of `ir`, zero-padded to `SPEC`.
    fn ir_bands(ir: &[f64], fft: &mut RealFft<f64>) -> Vec<f64> {
        let mut time = vec![0.0; SPEC];
        time[..ir.len()].copy_from_slice(ir);
        let (mut re, mut im) = (vec![0.0; SPEC / 2 + 1], vec![0.0; SPEC / 2 + 1]);
        fft.forward(&time, &mut re, &mut im);
        band_edges()
            .iter()
            .map(|&(a, b)| (a..b).map(|k| re[k] * re[k] + im[k] * im[k]).sum::<f64>())
            .collect()
    }

    /// Diffuse-field equalization of SADIE II D1, before and after colouring every
    /// response with one known filter (+8 dB one octave wide at 3 kHz, -6 dB above
    /// 10 kHz, minimum phase) as an unequalized measurement chain would:
    /// - equalizing removes the colouring: per direction and ear, third-octave levels
    ///   (250 Hz-16 kHz) of the two equalized sets agree within 1 dB (the residue is
    ///   third-octave smoothing of a one-octave bump and the filter truncation).
    /// - the equalized diffuse field is flat: smoothed power within 1 dB of 0 dB,
    ///   250 Hz-16 kHz.
    /// - one filter for both ears: every direction's per-bin interaural level ratio is
    ///   unchanged to 1e-9.
    #[test]
    fn diffuse_field_eq_removes_common_colouring() {
        use thermite_dsp::design::{minimum_phase, octave_smooth};
        use thermite_audio::spatial::binaural::{DiffuseFieldEq, diffuse_field_power};
        let (_, set) = sadie();
        let n = 4096;
        let mut fft = RealFft::<f64>::new(n);
        let bins = n / 2 + 1;
        let log_mag: Vec<f64> = (0..bins)
            .map(|k| {
                let f = (k as f64 * RATE / n as f64).max(1.0);
                let bump = 8.0 * (-0.5 * ((f / 3000.0).log2() / 0.5).powi(2)).exp();
                let shelf = -6.0 / (1.0 + (10_000.0 / f).powi(4));
                (bump + shelf) * std::f64::consts::LN_10 / 20.0
            })
            .collect();
        let mut full = vec![0.0; n];
        minimum_phase(&mut fft, &log_mag, &mut full);
        let coloured = set.filtered(&full[..1024]);

        let eq = DiffuseFieldEq::new(256);
        let a = set.diffuse_field_equalized(&eq, &mut fft);
        let b = coloured.diffuse_field_equalized(&eq, &mut fft);

        let mut spec = RealFft::<f64>::new(SPEC);
        let (mut worst, mut sum, mut count) = (0.0f64, 0.0, 0usize);
        for d in 0..set.directions.len() {
            for (ea, eb) in [(&a.left, &b.left), (&a.right, &b.right)] {
                let pa = ir_bands(&ea[d * a.taps..][..a.taps], &mut spec);
                let pb = ir_bands(&eb[d * b.taps..][..b.taps.min(SPEC)], &mut spec);
                for (x, y) in pa.iter().zip(&pb) {
                    let e = db(y / x).abs();
                    worst = worst.max(e);
                    sum += e;
                    count += 1;
                }
            }
        }
        println!(
            "equalized coloured vs equalized original: mean {:.3} dB, worst {worst:.3} dB",
            sum / count as f64
        );
        assert!(worst < 1.0, "colouring left after equalization: {worst} dB");

        for (name, s) in [("original", &a), ("coloured", &b)] {
            let p = octave_smooth(&diffuse_field_power(&s.as_hrirs(), &mut fft), 1.0 / 3.0);
            let (lo, hi) = (
                (250.0 * n as f64 / RATE) as usize,
                (16_000.0 * n as f64 / RATE) as usize,
            );
            let dev = p[lo..=hi].iter().map(|&v| db(v).abs()).fold(0.0f64, f64::max);
            println!("{name}: equalized diffuse field within {dev:.3} dB of flat");
            assert!(dev < 1.0, "{name}: diffuse field {dev} dB from flat");
        }

        let mut l = (vec![0.0; bins], vec![0.0; bins]);
        let mut r = (vec![0.0; bins], vec![0.0; bins]);
        let mut time = vec![0.0; n];
        let ratio = |s: &HrirSet,
                     d: usize,
                     fft: &mut RealFft<f64>,
                     l: &mut (Vec<f64>, Vec<f64>),
                     r: &mut (Vec<f64>, Vec<f64>),
                     time: &mut Vec<f64>|
         -> Vec<f64> {
            time.fill(0.0);
            time[..s.taps].copy_from_slice(&s.left[d * s.taps..][..s.taps]);
            fft.forward(time, &mut l.0, &mut l.1);
            time.fill(0.0);
            time[..s.taps].copy_from_slice(&s.right[d * s.taps..][..s.taps]);
            fft.forward(time, &mut r.0, &mut r.1);
            (0..l.0.len())
                .map(|k| (l.0[k] * l.0[k] + l.1[k] * l.1[k]) / (r.0[k] * r.0[k] + r.1[k] * r.1[k]))
                .collect()
        };
        for d in (0..set.directions.len()).step_by(97) {
            let before = ratio(&set, d, &mut fft, &mut l, &mut r, &mut time);
            let after = ratio(&a, d, &mut fft, &mut l, &mut r, &mut time);
            for (k, (x, y)) in before.iter().zip(&after).enumerate() {
                assert!(
                    (y / x - 1.0).abs() < 1e-9,
                    "direction {d} bin {k}: ILD ratio {y} vs {x}"
                );
            }
        }
    }

    /// The measured responses as `Ears`.
    fn measured(set: &HrirSet, fft: &mut RealFft<f64>) -> Ears {
        let taps = set.taps;
        measure(set.directions.len(), fft, |d, e| {
            (
                (if e == 0 { &set.left } else { &set.right })[d * taps..][..taps].to_vec(),
                0.0,
            )
        })
    }

    /// Order-3 SN3D encodings of `dirs`, `16` per direction.
    #[inline(always)]
    fn encodings(dirs: &[[f64; 3]]) -> Vec<f64> {
        let enc = Encoder::<D4, 3, 16>::new();
        let mut y = vec![0.0f64; dirs.len() * 16];
        for (d, dir) in dirs.iter().enumerate() {
            enc.encode(
                D4::splat(dir[0]),
                D4::splat(dir[1]),
                D4::splat(dir[2]),
                &mut y[d * 16..][..16],
            );
        }
        y
    }

    /// Indices of the horizontal (0 elevation) ring.
    fn ring(angles: &[(f64, f64)]) -> Vec<usize> {
        (0..angles.len()).filter(|&d| angles[d].1.abs() < 0.01).collect()
    }

    /// The default binaural decoder (`MagLs::new(512)`, order 3, area-weighted design on
    /// SADIE II D1 at 48 kHz) against the measured HRIRs it was designed from: a plane
    /// wave from every measured direction (1586), encoded and decoded through the
    /// filters, versus that direction's measured pair. Metrics (`probes/binaural_diag`):
    /// - level: mean |dB| error of each ear's third-octave power, 250 Hz-16 kHz.
    /// - ILD: mean |dB| error of the per-third-octave interaural level difference.
    /// - ring: mean |dB| error of the broadband ILD on the horizontal ring (72 directions).
    /// - @90: broadband ILD error at 90 degrees left.
    /// - ITD: mean |error| (us) of the MaxIACCe ITD on the ring.
    /// - coherence: mean |error| of the area-weighted diffuse-field interaural coherence
    ///   per third octave.
    ///
    /// Bounds: all are REGRESSION BASELINES (what order 3 achieves is set by the
    /// design, not by a physical law), measured when this test was written and bounded
    /// with a 15% margin (rounded up): level 0.97 -> 1.12 dB, ILD 1.15 -> 1.33 dB, ring
    /// 0.67 -> 0.78 dB, ITD 139 -> 160 us, coherence 0.053 -> 0.062. The @90 bound is a
    /// JND instead: 1 dB, the lateral ILD JND (Mills, "Lateralization of high-frequency
    /// tones", JASA 32(1), 1960: 0.5-1 dB, measured -0.10 dB). The ITD error far exceeds
    /// the ~20 us JND: an order-3 bus cannot carry high-frequency phase (the direct path,
    /// `direct_grid_matches_measured_hrirs`, is the fix). Every direction is evaluated,
    /// and the design itself dominates the run time.
    #[test]
    fn binaural_decoder_matches_measured_hrirs() {
        let (angles, set) = sadie();
        let d_n = set.directions.len();
        let weights = area_weights(&set.directions);
        let edges = band_edges();
        let mut fft = RealFft::<f64>::new(SPEC);
        let meas = measured(&set, &mut fft);
        let start = std::time::Instant::now();
        let mut h = set.as_hrirs();
        h.weights = Some(&weights);
        let filters = magls::<D4, 3, 16>(&h, &MagLs::new(LEN), &mut RealFft::<f64>::new(2048));
        let design = start.elapsed().as_secs_f64();
        let y = encodings(&set.directions);
        let dec = measure(d_n, &mut fft, |d, e| {
            let ir = (0..LEN)
                .map(|t| (0..16).map(|c| y[d * 16 + c] * filters[(e * 16 + c) * LEN + t]).sum())
                .collect();
            (ir, 0.0)
        });

        let all: Vec<usize> = (0..d_n).collect();
        let (level, ild) = level_and_ild(&meas, &dec, &all, &edges);
        let ring = ring(&angles);
        let broadband = |e: &Ears, d: usize| db(e.energy[d][0] / e.energy[d][1]);
        let ring_ild = ring
            .iter()
            .map(|&d| (broadband(&dec, d) - broadband(&meas, d)).abs())
            .sum::<f64>()
            / ring.len() as f64;
        let left90 = angles
            .iter()
            .position(|&(a, e)| (a - 90.0).abs() < 0.01 && e.abs() < 0.01)
            .expect("90 deg measured");
        let at90 = broadband(&dec, left90) - broadband(&meas, left90);
        let (mi, di) = (itds(&meas, &mut fft), itds(&dec, &mut fft));
        let itd = ring.iter().map(|&d| (di[d] - mi[d]).abs()).sum::<f64>() / ring.len() as f64;
        let (mc, dc) = (coherence(&meas, &weights, &edges), coherence(&dec, &weights, &edges));
        let coh = mc.iter().zip(&dc).map(|(a, b)| (a - b).abs()).sum::<f64>() / mc.len() as f64;
        println!(
            "SADIE MagLS: level {level:.3} dB, ILD {ild:.3} dB, ring {ring_ild:.3} dB, @90 {at90:+.3} dB, ITD {itd:.1} us, coherence {coh:.4} (design {design:.2} s)"
        );
        assert!(level <= 1.12, "level error {level} dB");
        assert!(ild <= 1.33, "ILD error {ild} dB");
        assert!(ring_ild <= 0.78, "ring ILD error {ring_ild} dB");
        assert!(at90.abs() <= 1.0, "ILD at 90 deg off by {at90} dB");
        assert!(itd <= 160.0, "ring ITD error {itd} us");
        assert!(coh <= 0.062, "coherence error {coh}");
    }

    /// iMagLS against plain MagLS on SADIE II D1 (both from `MagLs::new`, same weights,
    /// every direction evaluated as in `binaural_decoder_matches_measured_hrirs`). The
    /// refinement minimizes magnitude error plus ILD error, so per-band ILD error must
    /// fall. The level error may rise, by at most the 1 dB level JND (the papers report
    /// +1 to +1.7 dB at order 1, and order 3 has far less to give up).
    #[test]
    fn imagls_lowers_ild_error() {
        use thermite_audio::spatial::binaural::IMagLs;
        let (angles, set) = sadie();
        let d_n = set.directions.len();
        let weights = area_weights(&set.directions);
        let edges = band_edges();
        let mut fft = RealFft::<f64>::new(SPEC);
        let meas = measured(&set, &mut fft);
        let mut h = set.as_hrirs();
        h.weights = Some(&weights);
        let y = encodings(&set.directions);
        let ring = ring(&angles);
        let broadband = |e: &Ears, d: usize| db(e.energy[d][0] / e.energy[d][1]);
        let mut results = Vec::new();
        for imagls in [None, Some(IMagLs::new())] {
            let params = MagLs {
                imagls,
                ..MagLs::new(LEN)
            };
            let start = std::time::Instant::now();
            // The design at the machine's best f64 vectors (the refinement runs across
            // directions in them).
            let filters = thermite::dispatch_dyn!(for<S> |h: &thermite_audio::spatial::binaural::Hrirs<'_>,
                                                          params: &MagLs|
                    -> Vec<f64> {
                magls::<Vector<<S as SizedSimd<f64, i64, u64>>::fxN>, 3, 16>(h, params, &mut RealFft::<f64>::new(2048))
            });
            let design = start.elapsed().as_secs_f64();
            let dec = measure(d_n, &mut fft, |d, e| {
                let ir = (0..LEN)
                    .map(|t| (0..16).map(|c| y[d * 16 + c] * filters[(e * 16 + c) * LEN + t]).sum())
                    .collect();
                (ir, 0.0)
            });
            let all: Vec<usize> = (0..d_n).collect();
            let (level, ild) = level_and_ild(&meas, &dec, &all, &edges);
            let ring_ild = ring
                .iter()
                .map(|&d| (broadband(&dec, d) - broadband(&meas, d)).abs())
                .sum::<f64>()
                / ring.len() as f64;
            println!(
                "SADIE {}: level {level:.3} dB, ILD {ild:.3} dB, ring {ring_ild:.3} dB (design {design:.2} s)",
                if imagls.is_some() { "iMagLS" } else { "MagLS" }
            );
            results.push((level, ild, ring_ild));
        }
        let ((l0, i0, _), (l1, i1, _)) = (results[0], results[1]);
        assert!(i1 < i0, "iMagLS ILD error {i1} not below MagLS {i0}");
        assert!(l1 - l0 <= 1.0, "iMagLS level error {l1} vs MagLS {l0}");
    }

    /// Bilateral MagLS against head-centred MagLS on SADIE II D1 (both `MagLs::new`
    /// otherwise, every direction). A bilateral plane wave reaches ear `e` as that ear's
    /// decoded response delayed by its arrival offset (`Bilateral::plane_wave_offset`),
    /// which carries the interaural time difference the head-centred bus loses above
    /// ~1.5 kHz. Bounds: ring ITD error at most half the head-centred design's (Engel et
    /// al. 2021 report 291 -> 30 us at order 3). Level and band ILD error no more than
    /// the 1 dB JND above it.
    #[test]
    fn bimagls_lowers_itd_error() {
        use thermite_audio::spatial::binaural::Bilateral;
        let (angles, set) = sadie();
        let d_n = set.directions.len();
        let weights = area_weights(&set.directions);
        let edges = band_edges();
        let mut fft = RealFft::<f64>::new(SPEC);
        let meas = measured(&set, &mut fft);
        let mi = itds(&meas, &mut fft);
        let mut h = set.as_hrirs();
        h.weights = Some(&weights);
        let y = encodings(&set.directions);
        let ring = ring(&angles);
        let bi = Bilateral::new();
        let mut results = Vec::new();
        for (name, bilateral, cutoff) in [("MagLS", None, 1500.0), ("BiMagLS", Some(bi), 1500.0), ("BiMagLS 3k", Some(bi), 3000.0)] {
            let params = MagLs { bilateral, cutoff, ..MagLs::new(LEN) };
            let start = std::time::Instant::now();
            let filters = thermite::dispatch_dyn!(for<S> |h: &thermite_audio::spatial::binaural::Hrirs<'_>, params: &MagLs| -> Vec<f64> {
                magls::<Vector<<S as SizedSimd<f64, i64, u64>>::fxN>, 3, 16>(h, params, &mut RealFft::<f64>::new(2048))
            });
            let design = start.elapsed().as_secs_f64();
            let dec = measure(d_n, &mut fft, |d, e| {
                let ir = (0..LEN).map(|t| (0..16).map(|c| y[d * 16 + c] * filters[(e * 16 + c) * LEN + t]).sum()).collect();
                let tau = bilateral.map_or(0.0, |b| b.plane_wave_offset(e, set.directions[d]) * RATE);
                (ir, tau)
            });
            let all: Vec<usize> = (0..d_n).collect();
            let (level, ild) = level_and_ild(&meas, &dec, &all, &edges);
            let di = itds(&dec, &mut fft);
            let itd = ring.iter().map(|&d| (di[d] - mi[d]).abs()).sum::<f64>() / ring.len() as f64;
            let itd_all = all.iter().map(|&d| (di[d] - mi[d]).abs()).sum::<f64>() / d_n as f64;
            println!("SADIE {name}: level {level:.3} dB, ILD {ild:.3} dB, ring ITD {itd:.1} us, all ITD {itd_all:.1} us (design {design:.2} s)");
            results.push((level, ild, itd));
        }
        let (l0, i0, t0) = results[0];
        for &(l, i, t) in &results[1..] {
            assert!(t <= 0.5 * t0, "bilateral ring ITD error {t} us vs head-centred {t0} us");
            assert!(l <= l0 + 1.0 && i <= i0 + 1.0, "bilateral level {l} / ILD {i} vs {l0} / {i0}");
        }
    }

    /// Level and ILD error (dB), and mean |ITD error| (us) over `eval` and over the ring
    /// directions among it, of `grid` looked up at the measured directions `eval`.
    fn grid_errors(
        grid: &DirectGrid,
        set: &HrirSet,
        meas: &Ears,
        meas_itd: &[f64],
        eval: &[usize],
        angles: &[(f64, f64)],
        fft: &mut RealFft<f64>,
    ) -> [f64; 4] {
        let len = grid.len;
        let (mut l, mut r) = (vec![0.0f32; len], vec![0.0f32; len]);
        let mut taus = [0.0f64; 2];
        let dec = measure(eval.len(), fft, |i, e| {
            if e == 0 {
                taus = grid
                    .lookup(set.directions[eval[i]].map(|c| c as f32), &mut l, &mut r)
                    .map(f64::from);
            }
            let ir = if e == 0 { &l } else { &r };
            (ir.iter().map(|&v| v as f64).collect(), taus[e])
        });
        let (level, ild) = level_and_ild(meas, &dec, eval, &band_edges());
        let di = itds(&dec, fft);
        let errs: Vec<(bool, f64)> = eval
            .iter()
            .enumerate()
            .map(|(i, &d)| (angles[d].1.abs() < 0.01, (di[i] - meas_itd[d]).abs()))
            .collect();
        let on_ring: Vec<f64> = errs.iter().filter(|e| e.0).map(|e| e.1).collect();
        [
            level,
            ild,
            errs.iter().map(|e| e.1).sum::<f64>() / errs.len() as f64,
            on_ring.iter().sum::<f64>() / on_ring.len() as f64,
        ]
    }

    /// The direct path as shipped for per-source rendering: `DirectHrtf` (64 taps) of
    /// SADIE II D1 on the default grid, `grid()` = `gridded_on_rings(5.0)` (f32 storage
    /// and lookup), rendered as
    /// filter + onset delay against the measured pair. Metrics as in
    /// `binaural_decoder_matches_measured_hrirs`, with ITD over all evaluated directions and
    /// over the horizontal ring among them. Two runs:
    ///
    /// 1. Every measured direction from the full set. SADIE is measured on rings, so the
    ///    grid's samples are the measured directions, and a lookup there must return the
    ///    set's own split (filter and delay) up to f32: checked per direction (taps within
    ///    `1e-4` of the filter's peak, delays within `1e-3` samples, since f32 storage is `6e-8`
    ///    relative, and the f32 angles move a weight by a few `1e-6`). The metrics are
    ///    then the minimum-phase split's own error, REGRESSION BASELINES: level 0.16 ->
    ///    0.19 dB, ILD 0.11 -> 0.13 dB, ring ITD 9.1 -> 10.5 us (+15%), all-direction ITD
    ///    4.7 -> 7.1 us (+50%: parabolic peak refinement noise on a small value).
    /// 2. Held out: every other azimuth of each ring below 80 degrees removed from the set
    ///    (756 directions), the grid built from the rest and looked up at the removed
    ///    ones, so each lookup interpolates between measurements 10 degrees apart.
    ///    REGRESSION BASELINES: level 0.27 -> 0.31 dB, ILD 0.31 -> 0.36 dB, ITD all 6.2 ->
    ///    9.3 us (+50%), ring 12.5 -> 14.4 us (+15%). The equal-area octahedral map at 5
    ///    degrees (`gridded(5.0, 1.0)`, twice the samples of the held-out rings) must do
    ///    worse on the ring: its samples fall between the measured rings, so a lookup
    ///    interpolates twice (it measured 17.6 us).
    ///
    /// Every ITD error must also stay under the ~20 us ITD JND (Mills, "On the minimum
    /// audible angle", JASA 1958; Klumpp and Eady, JASA 1956: 10-20 us).
    #[test]
    fn direct_grid_matches_measured_hrirs() {
        let (angles, set) = sadie();
        let d_n = set.directions.len();
        let mut fft = RealFft::<f64>::new(SPEC);
        let meas = measured(&set, &mut fft);
        let meas_itd = itds(&meas, &mut fft);
        let len = 64;
        let split = |s: &HrirSet| {
            DirectHrtf::new(
                &s.as_hrirs(),
                len,
                &mut RealFft::<f64>::new(8 * s.taps.next_power_of_two()),
            )
        };

        let direct = split(&set);
        let grid = direct.grid();
        assert_eq!(
            (grid.size(), grid.samples()),
            (None, d_n),
            "SADIE is measured on rings, poles included"
        );
        let (mut l, mut r) = (vec![0.0f32; len], vec![0.0f32; len]);
        for (d, dir) in set.directions.iter().enumerate() {
            let tau = grid.lookup(dir.map(|c| c as f32), &mut l, &mut r);
            for (e, got) in [&l, &r].into_iter().enumerate() {
                let want = &direct.filters[(d * 2 + e) * len..][..len];
                let peak = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let diff = got
                    .iter()
                    .zip(want)
                    .fold(0.0f64, |m, (&g, &w)| m.max((g as f64 - w).abs()));
                assert!(
                    diff <= 1e-4 * peak,
                    "direction {d} ear {e}: filter off by {diff} (peak {peak})"
                );
                assert!(
                    (tau[e] as f64 - direct.delays[d][e]).abs() <= 1e-3,
                    "direction {d} ear {e}: delay {} vs {}",
                    tau[e],
                    direct.delays[d][e]
                );
            }
        }
        let all: Vec<usize> = (0..d_n).collect();
        let [level, ild, itd_all, itd_ring] = grid_errors(&grid, &set, &meas, &meas_itd, &all, &angles, &mut fft);
        println!(
            "SADIE DirectGrid rings, all dirs: level {level:.3} dB, ILD {ild:.3} dB, ITD all {itd_all:.2} us, ring {itd_ring:.2} us"
        );
        assert!(level <= 0.19, "level error {level} dB");
        assert!(ild <= 0.13, "ILD error {ild} dB");
        assert!(itd_all <= 7.1, "ITD error {itd_all} us (JND 20)");
        assert!(itd_ring <= 10.5, "ring ITD error {itd_ring} us (JND 20)");

        let held: Vec<usize> = (0..d_n)
            .filter(|&d| (angles[d].0 / 5.0).round() as i64 % 2 == 1 && angles[d].1.abs() < 80.0)
            .collect();
        let keep: Vec<usize> = (0..d_n).filter(|d| !held.contains(d)).collect();
        assert_eq!(held.len(), 756);
        let taps = set.taps;
        let pick = |v: &[f64]| -> Vec<f64> {
            keep.iter()
                .flat_map(|&d| v[d * taps..][..taps].iter().copied())
                .collect()
        };
        let sub = HrirSet {
            directions: keep.iter().map(|&d| set.directions[d]).collect(),
            left: pick(&set.left),
            right: pick(&set.right),
            taps,
            sample_rate: RATE,
        };
        let direct = split(&sub);
        let rings = direct.gridded_on_rings(5.0);
        assert_eq!(
            (rings.size(), rings.samples()),
            (None, keep.len()),
            "the kept set is still measured on rings"
        );
        let [level, ild, itd_all, itd_ring] = grid_errors(&rings, &set, &meas, &meas_itd, &held, &angles, &mut fft);
        let oct = grid_errors(
            &direct.gridded(5.0, 1.0),
            &set,
            &meas,
            &meas_itd,
            &held,
            &angles,
            &mut fft,
        )[3];
        println!(
            "SADIE DirectGrid rings, held out: level {level:.3} dB, ILD {ild:.3} dB, ITD all {itd_all:.2} us, ring {itd_ring:.2} us (octahedral 5 deg ring {oct:.2} us)"
        );
        assert!(level <= 0.31, "held-out level error {level} dB");
        assert!(ild <= 0.36, "held-out ILD error {ild} dB");
        assert!(itd_all <= 9.3, "held-out ITD error {itd_all} us (JND 20)");
        assert!(itd_ring <= 14.4, "held-out ring ITD error {itd_ring} us (JND 20)");
        assert!(itd_ring < oct, "rings {itd_ring} us vs octahedral {oct} us on the ring");
    }

    /// Impulse responses (`len` samples) of `AirFilter<_, 3>` set to the table's
    /// coefficients at four distances, one per lane.
    #[inline(always)]
    fn air_impulses(table: &thermite_audio::spatial::distance::AirTable<3>, ds: [f64; 4], len: usize) -> [Vec<f64>; 4] {
        use thermite_dsp::node::Node;
        use thermite_audio::spatial::distance::{AirCoefs, AirFilter};
        let c = ds.map(|d| table.coefs_scalar(d));
        let mut f = AirFilter::<D4, 3>::new(AirCoefs {
            p: D4::from_slice(&c.map(|c| c.p)),
            b0: D4::from_slice(&c.map(|c| c.b0)),
        });
        let mut h = [vec![0.0; len], vec![0.0; len], vec![0.0; len], vec![0.0; len]];
        for n in 0..len {
            let y = f.tick(if n == 0 { D4::ONE } else { D4::ZERO });
            for (k, h) in h.iter_mut().enumerate() {
                h[n] = y.extractv(k);
            }
        }
        h
    }

    /// The rendered air filter against ISO 9613-1 (20 C, 50%) at the geometric midpoint
    /// of every pair of consecutive `AirTable::<3>` entries (63 distances, 0.27-1931 m):
    /// the lerp's least favourable points, rendered by the node rather than read from the
    /// closed form (`distance::air_table_tracks_iso` checks the closed form of the
    /// table). Metric (as `distance::iso_errors`): per distance, loss `-20 log10 |H|` of the measured impulse response (2^15
    /// samples, FFT) against `alpha(f) d`, both capped at 60 dB, over 120 log-spaced
    /// bins from 125 Hz to 20 kHz, counting only bins where either is within 30 dB of
    /// DC. Reports rms and max |error|.
    ///
    /// Bounds: the dense measurement of this design, as in `air_table_tracks_iso`
    /// (rms 0.2 / max 1.0 dB to 50 m, 2.5 / 10 dB beyond: the N2-relaxation floor every
    /// order-3 model shares). Truncation is checked, not assumed: the last eighth of each
    /// response holds under `1e-20` of its energy, so it moves |H| by under 1e-9 dB.
    #[test]
    fn air_filter_renders_iso_between_entries() {
        use thermite_audio::spatial::distance::{AirTable, iso9613_alpha};
        const T: usize = 1 << 15;
        let table = AirTable::<3>::new(RATE, 20.0, 50.0, 101.325);
        let mids: Vec<f64> = (0..AirTable::<3>::ENTRIES - 1)
            .map(|i| (AirTable::<3>::entry_distance(i) * AirTable::<3>::entry_distance(i + 1)).sqrt())
            .collect();
        let bins: Vec<usize> = (0..120)
            .map(|i| (125.0 * 160f64.powf(i as f64 / 119.0) * T as f64 / RATE).round() as usize)
            .collect();
        let mut fft = RealFft::<f64>::new(T);
        let (mut re, mut im) = (vec![0.0; T / 2 + 1], vec![0.0; T / 2 + 1]);
        let (mut worst_near, mut worst_far) = ((0.0f64, 0.0f64), (0.0f64, 0.0f64));
        for group in mids.chunks(4) {
            let ds: [f64; 4] = core::array::from_fn(|k| group[k.min(group.len() - 1)]);
            let h = air_impulses(&table, ds, T);
            for (k, &d) in ds.iter().enumerate().take(group.len()) {
                let total: f64 = h[k].iter().map(|v| v * v).sum();
                let tail: f64 = h[k][T - T / 8..].iter().map(|v| v * v).sum();
                assert!(tail <= 1e-20 * total, "{d} m: response not settled ({tail} of {total})");
                fft.forward(&h[k], &mut re, &mut im);
                let (mut sum, mut max, mut count) = (0.0, 0.0f64, 0);
                for &b in &bins {
                    let f = b as f64 * RATE / T as f64;
                    let m = (-10.0 * (re[b] * re[b] + im[b] * im[b]).log10()).min(60.0);
                    let t = (iso9613_alpha(f, 20.0, 50.0, 101.325) * d).min(60.0);
                    if m.min(t) <= 30.0 {
                        sum += (m - t) * (m - t);
                        max = max.max((m - t).abs());
                        count += 1;
                    }
                }
                let rms = (sum / count as f64).sqrt();
                let (near, (r, x)) = if d <= 50.0 {
                    (true, (0.2, 1.0))
                } else {
                    (false, (2.5, 10.0))
                };
                let worst = if near { &mut worst_near } else { &mut worst_far };
                *worst = (worst.0.max(rms), worst.1.max(max));
                assert!(rms <= r && max <= x, "{d:.2} m: rms {rms} max {max} dB");
            }
        }
        println!(
            "air vs ISO between entries: to 50 m rms/max {:.3}/{:.3} dB, beyond {:.3}/{:.3} dB",
            worst_near.0, worst_near.1, worst_far.0, worst_far.1
        );
    }

    /// Exaggerated Doppler, rendered: a source passing at 40 m/s, 10 m off its line (x
    /// from -60 m), plays a 500 Hz sine through `Propagation` with each block's target the
    /// warped delay `scale.delay_scalar(r(te) fs / c)` at the block end `te`. Three
    /// voices as `(sin, cos)` lane pairs: physical, `Uniform { 2 }` and `Near { 3, 10 m }`.
    ///
    /// Derivation (as `motion::smoothed_motion_has_no_update_rate_warble`): the delay
    /// ramps linearly to each target, so the phase gained over block `b` is exactly
    /// `w (B - (D'(te) - D'(te - B)))`, and the block's measured mean frequency equals that
    /// analytic secant of the warped Doppler curve up to the cubic read's error `e`
    /// (`propagation::cubic_bound(w^3)`), which turns the read `(sin, cos)` by at most
    /// `asin(sqrt(2) e)`: bound `2 asin(sqrt(2) e) / B` per block. For `Uniform { k }`
    /// the secant is exactly `k` times the physical one's offset from `w`, so the two
    /// measured offsets satisfy `|(w - f_k) - k (w - f_1)| <= (1 + k)` times that bound.
    /// The pass is followed for 1000 blocks (2.7 s) after every voice's first arrival.
    #[test]
    fn exaggerated_doppler_pass_by_follows_its_curve() {
        use thermite_dsp::node::{Node, Owned};
        use thermite_audio::spatial::distance::speed_of_sound;
        use thermite_audio::spatial::propagation::{DopplerScale, Propagation};
        const B: usize = 128;
        let c = speed_of_sound(20.0, 50.0, 101.325);
        let w = std::f64::consts::TAU * 500.0 / RATE;
        let k = 2.0;
        let scales = [
            DopplerScale::physical(),
            DopplerScale::uniform(k),
            DopplerScale::near(3.0, 10.0, RATE, c),
        ];
        let delay = |s: &DopplerScale<f64>, t: f64| {
            let x = -60.0 + 40.0 * t / RATE;
            s.delay_scalar((x * x + 100.0).sqrt() * RATE / c)
        };
        // Voices 0, 1 in line 0 (lanes 0-1, 2-3), voice 2 in every lane of line 1.
        let mut lines = [
            Owned::new(Propagation::<D4>::new(24_000, 0.9, 1e9)),
            Owned::new(Propagation::<D4>::new(24_000, 0.9, 1e9)),
        ];
        let e = super::propagation::cubic_bound(w * w * w);
        let bound = 2.0 * (2f64.sqrt() * e).asin() / B as f64 + 1e-9;
        let (w0, blocks) = (140usize, 1000usize);
        let mut raw = [0.0f64; 3];
        let mut worst = [0.0f64; 3];
        let mut swing = [0.0f64; 3];
        let mut n = 0usize;
        for blk in 0..w0 + blocks + 1 {
            let te = ((blk + 1) * B) as f64;
            let d = scales.each_ref().map(|s| delay(s, te));
            let targets = [D4::from_slice(&[d[0], d[0], d[1], d[1]]), D4::splat(d[2])];
            for (line, t) in lines.iter_mut().zip(targets) {
                if blk == 0 {
                    line.parts().0.snap(t);
                } else {
                    line.parts().0.set_target(t, B);
                }
            }
            let mut gain = [0.0f64; 3];
            for _ in 0..B {
                let (s, co) = (w * n as f64).sin_cos();
                let x = D4::from_slice(&[s, co, s, co]);
                let (y0, y1) = (lines[0].tick(x), lines[1].tick(x));
                let pairs = [
                    (y0.extractv(0), y0.extractv(1)),
                    (y0.extractv(2), y0.extractv(3)),
                    (y1.extractv(0), y1.extractv(1)),
                ];
                for (v, (ys, yc)) in pairs.into_iter().enumerate() {
                    let r = ys.atan2(yc);
                    gain[v] +=
                        (r - raw[v] + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
                    raw[v] = r;
                }
                n += 1;
            }
            if blk <= w0 {
                continue;
            }
            let f = gain.map(|g| g / B as f64);
            for v in 0..3 {
                let secant = w * (1.0 - (delay(&scales[v], te) - delay(&scales[v], te - B as f64)) / B as f64);
                worst[v] = worst[v].max((f[v] - secant).abs());
                swing[v] = swing[v].max((f[v] / w - 1.0).abs());
                assert!(
                    (f[v] - secant).abs() <= bound,
                    "voice {v} block {blk}: {} vs secant {secant}",
                    f[v]
                );
            }
            let rel = (w - f[1]) - k * (w - f[0]);
            assert!(
                rel.abs() <= (1.0 + k) * bound,
                "block {blk}: uniform offset {} vs {k} x {}",
                w - f[1],
                w - f[0]
            );
        }
        println!(
            "Doppler pass-by: worst |f - secant| {:.2e} {:.2e} {:.2e} rad/sample (bound {bound:.2e}); max |f / f0 - 1| {:.4} {:.4} {:.4}",
            worst[0], worst[1], worst[2], swing[0], swing[1], swing[2]
        );
    }
}
