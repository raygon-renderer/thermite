//! Straight-line planar radix bodies for the Stockham stages ([`crate::algorithm::stockham`]):
//! `tdft{r}` is a body stage's butterfly with its output twiddles fused in (output `j` times the
//! splatted stage twiddle `w[j - 1]`, DIF as the table stores them), `sdft{r}` the plain butterfly
//! of a last stage. Radices 5 and 7 and the primes 11 and 13 (larger straight-line bodies lose to
//! the runtime-`p` loop: they are frontend-bound).
//!
//! The constants come from the Stockham table the stage already reads, so its layout is
//! unchanged: `tk{r}` / `sk{r}` build them from the odd-radix tail (5, 7) or the prime stage's own
//! roots, with the direction from the rotation sign (`+/-1`).
//!
//! Written by `python gen_dag.py write-stages` (`python/fft_small/`): the same genfft-style DAG
//! generator as [`crate::small`], every body checked against an mpmath DFT (times random
//! twiddles) in both directions. Regenerate rather than hand-edit.

use thermite::prelude::*;
use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use crate::algorithm::stockham::RealElement;

/// Radix 5, DIF-twiddled: 52 real-vector ops (16 of them the twiddles), 4 constants ([`tk5`]).
#[inline(always)]
pub fn tdft5<C: ComplexVector>(a: [C; 5], w: &[C; 4], k: &[C::Real; 4]) -> [C; 5] {
    let [a0, a1, a2, a3, a4] = a;
    let (w1r, w1i) = (w[0].re(), w[0].im());
    let (w2r, w2i) = (w[1].re(), w[1].im());
    let (w3r, w3i) = (w[2].re(), w[2].im());
    let (w4r, w4i) = (w[3].re(), w[3].im());
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = v4 + v6;
    let v11 = v4 - v6;
    let v12 = v5 + v7;
    let v13 = v5 - v7;
    let v14 = v2 + v8;
    let v15 = v2 - v8;
    let v16 = v3 + v9;
    let v17 = v3 - v9;
    let v18 = v1 + v16;
    let v19 = v12 + v18;
    let v20 = v16.mul_adde(k[0], v1);
    let v21 = v16.nmul_adde(k[1], v1);
    let v22 = v12.mul_adde(k[0], v21);
    let v23 = v12.nmul_adde(k[1], v20);
    let v24 = v0 + v14;
    let v25 = v10 + v24;
    let v26 = v14.mul_adde(k[0], v0);
    let v27 = v14.nmul_adde(k[1], v0);
    let v28 = v10.mul_adde(k[0], v27);
    let v29 = v10.nmul_adde(k[1], v26);
    let v30 = v13 * k[2];
    let v31 = v17.mul_adde(k[3], v30);
    let v32 = v13 * k[3];
    let v33 = v17.mul_sube(k[2], v32);
    let v34 = v28 + v33;
    let v35 = v28 - v33;
    let v36 = v29 + v31;
    let v37 = v29 - v31;
    let v38 = v11 * k[2];
    let v39 = v15.nmul_sube(k[3], v38);
    let v40 = v11 * k[3];
    let v41 = v15.nmul_adde(k[2], v40);
    let v42 = v22 + v41;
    let v43 = v22 - v41;
    let v44 = v43 * w3i;
    let v45 = v35.mul_sube(w3r, v44);
    let v46 = v43 * w3r;
    let v47 = v35.mul_adde(w3i, v46);
    let v48 = v42 * w2i;
    let v49 = v34.mul_sube(w2r, v48);
    let v50 = v42 * w2r;
    let v51 = v34.mul_adde(w2i, v50);
    let v52 = v23 + v39;
    let v53 = v23 - v39;
    let v54 = v53 * w4i;
    let v55 = v37.mul_sube(w4r, v54);
    let v56 = v53 * w4r;
    let v57 = v37.mul_adde(w4i, v56);
    let v58 = v52 * w1i;
    let v59 = v36.mul_sube(w1r, v58);
    let v60 = v52 * w1r;
    let v61 = v36.mul_adde(w1i, v60);
    [C::from_parts(v25, v19), C::from_parts(v59, v61), C::from_parts(v49, v51), C::from_parts(v45, v47), C::from_parts(v55, v57)]
}

/// The constants of [`tdft5`], splatted, from the odd-radix tail (`OddRoots` order) and the rotation sign.
///
/// # Safety
///
/// `roots` points to those roots (unread for radix 8).
#[inline(always)]
pub unsafe fn tk5<C: ComplexVector>(roots: *const Complex<RealElement<C>>, sign: C::Real) -> [C::Real; 4] {
    unsafe {
        [
            C::Real::splat((*roots.add(1)).re),
            -C::Real::splat((*roots.add(2)).re),
            C::Real::splat((*roots.add(2)).im).mul_sign(sign),
            C::Real::splat((*roots.add(1)).im).mul_sign(sign),
        ]
    }
}

/// `N = 5`: 36 real-vector ops, 4 constants ([`sk5`]).
#[inline(always)]
pub fn sdft5<C: ComplexVector>(a: [C; 5], k: &[C::Real; 4]) -> [C; 5] {
    let [a0, a1, a2, a3, a4] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = v4 + v6;
    let v11 = v4 - v6;
    let v12 = v5 + v7;
    let v13 = v5 - v7;
    let v14 = v2 + v8;
    let v15 = v2 - v8;
    let v16 = v3 + v9;
    let v17 = v3 - v9;
    let v18 = v1 + v16;
    let v19 = v12 + v18;
    let v20 = v16.mul_adde(k[0], v1);
    let v21 = v16.nmul_adde(k[1], v1);
    let v22 = v12.mul_adde(k[0], v21);
    let v23 = v12.nmul_adde(k[1], v20);
    let v24 = v0 + v14;
    let v25 = v10 + v24;
    let v26 = v14.mul_adde(k[0], v0);
    let v27 = v14.nmul_adde(k[1], v0);
    let v28 = v10.mul_adde(k[0], v27);
    let v29 = v10.nmul_adde(k[1], v26);
    let v30 = v13 * k[2];
    let v31 = v17.mul_adde(k[3], v30);
    let v32 = v29 + v31;
    let v33 = v29 - v31;
    let v34 = v13 * k[3];
    let v35 = v17.mul_sube(k[2], v34);
    let v36 = v28 + v35;
    let v37 = v28 - v35;
    let v38 = v11 * k[2];
    let v39 = v15.nmul_sube(k[3], v38);
    let v40 = v23 + v39;
    let v41 = v23 - v39;
    let v42 = v11 * k[3];
    let v43 = v15.nmul_adde(k[2], v42);
    let v44 = v22 + v43;
    let v45 = v22 - v43;
    [C::from_parts(v25, v19), C::from_parts(v32, v40), C::from_parts(v36, v44), C::from_parts(v37, v45), C::from_parts(v33, v41)]
}

/// The constants of [`sdft5`], splatted, from the odd-radix tail (`OddRoots` order) and the rotation sign.
///
/// # Safety
///
/// `roots` points to those roots (unread for radix 8).
#[inline(always)]
pub unsafe fn sk5<C: ComplexVector>(roots: *const Complex<RealElement<C>>, sign: C::Real) -> [C::Real; 4] {
    unsafe {
        [
            C::Real::splat((*roots.add(1)).re),
            -C::Real::splat((*roots.add(2)).re),
            C::Real::splat((*roots.add(2)).im).mul_sign(sign),
            C::Real::splat((*roots.add(1)).im).mul_sign(sign),
        ]
    }
}

/// Radix 7, DIF-twiddled: 90 real-vector ops (24 of them the twiddles), 6 constants ([`tk7`]).
#[inline(always)]
pub fn tdft7<C: ComplexVector>(a: [C; 7], w: &[C; 6], k: &[C::Real; 6]) -> [C; 7] {
    let [a0, a1, a2, a3, a4, a5, a6] = a;
    let (w1r, w1i) = (w[0].re(), w[0].im());
    let (w2r, w2i) = (w[1].re(), w[1].im());
    let (w3r, w3i) = (w[2].re(), w[2].im());
    let (w4r, w4i) = (w[3].re(), w[3].im());
    let (w5r, w5i) = (w[4].re(), w[4].im());
    let (w6r, w6i) = (w[5].re(), w[5].im());
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = v6 + v8;
    let v15 = v6 - v8;
    let v16 = v7 + v9;
    let v17 = v7 - v9;
    let v18 = v4 + v10;
    let v19 = v4 - v10;
    let v20 = v5 + v11;
    let v21 = v5 - v11;
    let v22 = v2 + v12;
    let v23 = v2 - v12;
    let v24 = v3 + v13;
    let v25 = v3 - v13;
    let v26 = v1 + v24;
    let v27 = v20 + v26;
    let v28 = v16 + v27;
    let v29 = v24.mul_adde(k[0], v1);
    let v30 = v20.nmul_adde(k[1], v29);
    let v31 = v16.nmul_adde(k[2], v30);
    let v32 = v24.nmul_adde(k[1], v1);
    let v33 = v24.nmul_adde(k[2], v1);
    let v34 = v20.mul_adde(k[0], v33);
    let v35 = v20.nmul_adde(k[2], v32);
    let v36 = v16.mul_adde(k[0], v35);
    let v37 = v16.nmul_adde(k[1], v34);
    let v38 = v0 + v22;
    let v39 = v18 + v38;
    let v40 = v14 + v39;
    let v41 = v22.mul_adde(k[0], v0);
    let v42 = v18.nmul_adde(k[1], v41);
    let v43 = v14.nmul_adde(k[2], v42);
    let v44 = v22.nmul_adde(k[1], v0);
    let v45 = v22.nmul_adde(k[2], v0);
    let v46 = v18.mul_adde(k[0], v45);
    let v47 = v18.nmul_adde(k[2], v44);
    let v48 = v14.mul_adde(k[0], v47);
    let v49 = v14.nmul_adde(k[1], v46);
    let v50 = v21 * k[3];
    let v51 = v25.mul_adde(k[4], v50);
    let v52 = v17.mul_adde(k[5], v51);
    let v53 = v43 + v52;
    let v54 = v43 - v52;
    let v55 = v21 * k[5];
    let v56 = v25.mul_sube(k[3], v55);
    let v57 = v17.nmul_adde(k[4], v56);
    let v58 = v21 * k[4];
    let v59 = v25.mul_sube(k[5], v58);
    let v60 = v17.mul_adde(k[3], v59);
    let v61 = v49 + v60;
    let v62 = v49 - v60;
    let v63 = v48 + v57;
    let v64 = v48 - v57;
    let v65 = v19 * k[3];
    let v66 = v23.nmul_sube(k[4], v65);
    let v67 = v15.nmul_adde(k[5], v66);
    let v68 = v31 + v67;
    let v69 = v31 - v67;
    let v70 = v69 * w6i;
    let v71 = v54.mul_sube(w6r, v70);
    let v72 = v69 * w6r;
    let v73 = v54.mul_adde(w6i, v72);
    let v74 = v68 * w1i;
    let v75 = v53.mul_sube(w1r, v74);
    let v76 = v68 * w1r;
    let v77 = v53.mul_adde(w1i, v76);
    let v78 = v19 * k[5];
    let v79 = v23.nmul_adde(k[3], v78);
    let v80 = v15.mul_adde(k[4], v79);
    let v81 = v19 * k[4];
    let v82 = v23.nmul_adde(k[5], v81);
    let v83 = v15.nmul_adde(k[3], v82);
    let v84 = v37 + v83;
    let v85 = v37 - v83;
    let v86 = v85 * w4i;
    let v87 = v62.mul_sube(w4r, v86);
    let v88 = v85 * w4r;
    let v89 = v62.mul_adde(w4i, v88);
    let v90 = v84 * w3i;
    let v91 = v61.mul_sube(w3r, v90);
    let v92 = v84 * w3r;
    let v93 = v61.mul_adde(w3i, v92);
    let v94 = v36 + v80;
    let v95 = v36 - v80;
    let v96 = v95 * w5i;
    let v97 = v64.mul_sube(w5r, v96);
    let v98 = v95 * w5r;
    let v99 = v64.mul_adde(w5i, v98);
    let v100 = v94 * w2i;
    let v101 = v63.mul_sube(w2r, v100);
    let v102 = v94 * w2r;
    let v103 = v63.mul_adde(w2i, v102);
    [C::from_parts(v40, v28), C::from_parts(v75, v77), C::from_parts(v101, v103), C::from_parts(v91, v93), C::from_parts(v87, v89), C::from_parts(v97, v99), C::from_parts(v71, v73)]
}

/// The constants of [`tdft7`], splatted, from the odd-radix tail (`OddRoots` order) and the rotation sign.
///
/// # Safety
///
/// `roots` points to those roots (unread for radix 8).
#[inline(always)]
pub unsafe fn tk7<C: ComplexVector>(roots: *const Complex<RealElement<C>>, sign: C::Real) -> [C::Real; 6] {
    unsafe {
        [
            C::Real::splat((*roots.add(3)).re),
            -C::Real::splat((*roots.add(4)).re),
            -C::Real::splat((*roots.add(5)).re),
            C::Real::splat((*roots.add(4)).im).mul_sign(sign),
            C::Real::splat((*roots.add(3)).im).mul_sign(sign),
            C::Real::splat((*roots.add(5)).im).mul_sign(sign),
        ]
    }
}

/// `N = 7`: 66 real-vector ops, 6 constants ([`sk7`]).
#[inline(always)]
pub fn sdft7<C: ComplexVector>(a: [C; 7], k: &[C::Real; 6]) -> [C; 7] {
    let [a0, a1, a2, a3, a4, a5, a6] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = v6 + v8;
    let v15 = v6 - v8;
    let v16 = v7 + v9;
    let v17 = v7 - v9;
    let v18 = v4 + v10;
    let v19 = v4 - v10;
    let v20 = v5 + v11;
    let v21 = v5 - v11;
    let v22 = v2 + v12;
    let v23 = v2 - v12;
    let v24 = v3 + v13;
    let v25 = v3 - v13;
    let v26 = v21 * k[3];
    let v27 = v25.mul_adde(k[4], v26);
    let v28 = v17.mul_adde(k[5], v27);
    let v29 = v21 * k[5];
    let v30 = v25.mul_sube(k[3], v29);
    let v31 = v17.nmul_adde(k[4], v30);
    let v32 = v21 * k[4];
    let v33 = v25.mul_sube(k[5], v32);
    let v34 = v17.mul_adde(k[3], v33);
    let v35 = v19 * k[3];
    let v36 = v23.nmul_sube(k[4], v35);
    let v37 = v15.nmul_adde(k[5], v36);
    let v38 = v19 * k[5];
    let v39 = v23.nmul_adde(k[3], v38);
    let v40 = v15.mul_adde(k[4], v39);
    let v41 = v19 * k[4];
    let v42 = v23.nmul_adde(k[5], v41);
    let v43 = v15.nmul_adde(k[3], v42);
    let v44 = v1 + v24;
    let v45 = v20 + v44;
    let v46 = v16 + v45;
    let v47 = v24.mul_adde(k[0], v1);
    let v48 = v20.nmul_adde(k[1], v47);
    let v49 = v16.nmul_adde(k[2], v48);
    let v50 = v49 + v37;
    let v51 = v49 - v37;
    let v52 = v24.nmul_adde(k[1], v1);
    let v53 = v24.nmul_adde(k[2], v1);
    let v54 = v20.mul_adde(k[0], v53);
    let v55 = v20.nmul_adde(k[2], v52);
    let v56 = v16.mul_adde(k[0], v55);
    let v57 = v16.nmul_adde(k[1], v54);
    let v58 = v57 + v43;
    let v59 = v57 - v43;
    let v60 = v56 + v40;
    let v61 = v56 - v40;
    let v62 = v0 + v22;
    let v63 = v18 + v62;
    let v64 = v14 + v63;
    let v65 = v22.mul_adde(k[0], v0);
    let v66 = v18.nmul_adde(k[1], v65);
    let v67 = v14.nmul_adde(k[2], v66);
    let v68 = v67 + v28;
    let v69 = v67 - v28;
    let v70 = v22.nmul_adde(k[1], v0);
    let v71 = v22.nmul_adde(k[2], v0);
    let v72 = v18.mul_adde(k[0], v71);
    let v73 = v18.nmul_adde(k[2], v70);
    let v74 = v14.mul_adde(k[0], v73);
    let v75 = v14.nmul_adde(k[1], v72);
    let v76 = v75 + v34;
    let v77 = v75 - v34;
    let v78 = v74 + v31;
    let v79 = v74 - v31;
    [C::from_parts(v64, v46), C::from_parts(v68, v50), C::from_parts(v78, v60), C::from_parts(v76, v58), C::from_parts(v77, v59), C::from_parts(v79, v61), C::from_parts(v69, v51)]
}

/// The constants of [`sdft7`], splatted, from the odd-radix tail (`OddRoots` order) and the rotation sign.
///
/// # Safety
///
/// `roots` points to those roots (unread for radix 8).
#[inline(always)]
pub unsafe fn sk7<C: ComplexVector>(roots: *const Complex<RealElement<C>>, sign: C::Real) -> [C::Real; 6] {
    unsafe {
        [
            C::Real::splat((*roots.add(3)).re),
            -C::Real::splat((*roots.add(4)).re),
            -C::Real::splat((*roots.add(5)).re),
            C::Real::splat((*roots.add(4)).im).mul_sign(sign),
            C::Real::splat((*roots.add(3)).im).mul_sign(sign),
            C::Real::splat((*roots.add(5)).im).mul_sign(sign),
        ]
    }
}

/// Radix 11, DIF-twiddled: 190 real-vector ops (40 of them the twiddles), 10 constants ([`tk11`]).
#[inline(always)]
pub fn tdft11<C: ComplexVector>(a: [C; 11], w: &[C; 10], k: &[C::Real; 10]) -> [C; 11] {
    let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10] = a;
    let (w1r, w1i) = (w[0].re(), w[0].im());
    let (w2r, w2i) = (w[1].re(), w[1].im());
    let (w3r, w3i) = (w[2].re(), w[2].im());
    let (w4r, w4i) = (w[3].re(), w[3].im());
    let (w5r, w5i) = (w[4].re(), w[4].im());
    let (w6r, w6i) = (w[5].re(), w[5].im());
    let (w7r, w7i) = (w[6].re(), w[6].im());
    let (w8r, w8i) = (w[7].re(), w[7].im());
    let (w9r, w9i) = (w[8].re(), w[8].im());
    let (w10r, w10i) = (w[9].re(), w[9].im());
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = a7.re();
    let v15 = a7.im();
    let v16 = a8.re();
    let v17 = a8.im();
    let v18 = a9.re();
    let v19 = a9.im();
    let v20 = a10.re();
    let v21 = a10.im();
    let v22 = v10 + v12;
    let v23 = v10 - v12;
    let v24 = v11 + v13;
    let v25 = v11 - v13;
    let v26 = v8 + v14;
    let v27 = v8 - v14;
    let v28 = v9 + v15;
    let v29 = v9 - v15;
    let v30 = v6 + v16;
    let v31 = v6 - v16;
    let v32 = v7 + v17;
    let v33 = v7 - v17;
    let v34 = v4 + v18;
    let v35 = v4 - v18;
    let v36 = v5 + v19;
    let v37 = v5 - v19;
    let v38 = v2 + v20;
    let v39 = v2 - v20;
    let v40 = v3 + v21;
    let v41 = v3 - v21;
    let v42 = v1 + v40;
    let v43 = v36 + v42;
    let v44 = v32 + v43;
    let v45 = v28 + v44;
    let v46 = v24 + v45;
    let v47 = v40.mul_adde(k[0], v1);
    let v48 = v36.mul_adde(k[1], v47);
    let v49 = v32.nmul_adde(k[2], v48);
    let v50 = v28.nmul_adde(k[3], v49);
    let v51 = v24.nmul_adde(k[4], v50);
    let v52 = v40.mul_adde(k[1], v1);
    let v53 = v36.nmul_adde(k[3], v52);
    let v54 = v32.nmul_adde(k[4], v53);
    let v55 = v28.nmul_adde(k[2], v54);
    let v56 = v24.mul_adde(k[0], v55);
    let v57 = v40.nmul_adde(k[2], v1);
    let v58 = v36.nmul_adde(k[4], v57);
    let v59 = v32.mul_adde(k[1], v58);
    let v60 = v28.mul_adde(k[0], v59);
    let v61 = v24.nmul_adde(k[3], v60);
    let v62 = v40.nmul_adde(k[3], v1);
    let v63 = v40.nmul_adde(k[4], v1);
    let v64 = v36.mul_adde(k[0], v63);
    let v65 = v36.nmul_adde(k[2], v62);
    let v66 = v32.mul_adde(k[0], v65);
    let v67 = v32.nmul_adde(k[3], v64);
    let v68 = v28.mul_adde(k[1], v67);
    let v69 = v28.nmul_adde(k[4], v66);
    let v70 = v24.mul_adde(k[1], v69);
    let v71 = v24.nmul_adde(k[2], v68);
    let v72 = v0 + v38;
    let v73 = v34 + v72;
    let v74 = v30 + v73;
    let v75 = v26 + v74;
    let v76 = v22 + v75;
    let v77 = v38.mul_adde(k[0], v0);
    let v78 = v34.mul_adde(k[1], v77);
    let v79 = v30.nmul_adde(k[2], v78);
    let v80 = v26.nmul_adde(k[3], v79);
    let v81 = v22.nmul_adde(k[4], v80);
    let v82 = v38.mul_adde(k[1], v0);
    let v83 = v34.nmul_adde(k[3], v82);
    let v84 = v30.nmul_adde(k[4], v83);
    let v85 = v26.nmul_adde(k[2], v84);
    let v86 = v22.mul_adde(k[0], v85);
    let v87 = v38.nmul_adde(k[2], v0);
    let v88 = v34.nmul_adde(k[4], v87);
    let v89 = v30.mul_adde(k[1], v88);
    let v90 = v26.mul_adde(k[0], v89);
    let v91 = v22.nmul_adde(k[3], v90);
    let v92 = v38.nmul_adde(k[3], v0);
    let v93 = v38.nmul_adde(k[4], v0);
    let v94 = v34.mul_adde(k[0], v93);
    let v95 = v34.nmul_adde(k[2], v92);
    let v96 = v30.mul_adde(k[0], v95);
    let v97 = v30.nmul_adde(k[3], v94);
    let v98 = v26.mul_adde(k[1], v97);
    let v99 = v26.nmul_adde(k[4], v96);
    let v100 = v22.mul_adde(k[1], v99);
    let v101 = v22.nmul_adde(k[2], v98);
    let v102 = v37 * k[5];
    let v103 = v41.mul_adde(k[6], v102);
    let v104 = v33.mul_adde(k[7], v103);
    let v105 = v29.mul_adde(k[8], v104);
    let v106 = v25.mul_adde(k[9], v105);
    let v107 = v81 + v106;
    let v108 = v81 - v106;
    let v109 = v37 * k[8];
    let v110 = v41.mul_adde(k[5], v109);
    let v111 = v33.nmul_adde(k[9], v110);
    let v112 = v29.nmul_adde(k[7], v111);
    let v113 = v25.nmul_adde(k[6], v112);
    let v114 = v86 + v113;
    let v115 = v86 - v113;
    let v116 = v37 * k[9];
    let v117 = v41.mul_sube(k[7], v116);
    let v118 = v33.nmul_adde(k[5], v117);
    let v119 = v29.mul_adde(k[6], v118);
    let v120 = v25.mul_adde(k[8], v119);
    let v121 = v91 + v120;
    let v122 = v91 - v120;
    let v123 = v37 * k[7];
    let v124 = v41.mul_sube(k[8], v123);
    let v125 = v33.mul_adde(k[6], v124);
    let v126 = v29.mul_adde(k[9], v125);
    let v127 = v25.nmul_adde(k[5], v126);
    let v128 = v37 * k[6];
    let v129 = v41.mul_sube(k[9], v128);
    let v130 = v33.mul_adde(k[8], v129);
    let v131 = v29.nmul_adde(k[5], v130);
    let v132 = v25.mul_adde(k[7], v131);
    let v133 = v101 + v132;
    let v134 = v101 - v132;
    let v135 = v100 + v127;
    let v136 = v100 - v127;
    let v137 = v35 * k[5];
    let v138 = v39.nmul_sube(k[6], v137);
    let v139 = v31.nmul_adde(k[7], v138);
    let v140 = v27.nmul_adde(k[8], v139);
    let v141 = v23.nmul_adde(k[9], v140);
    let v142 = v51 + v141;
    let v143 = v51 - v141;
    let v144 = v143 * w10i;
    let v145 = v108.mul_sube(w10r, v144);
    let v146 = v143 * w10r;
    let v147 = v108.mul_adde(w10i, v146);
    let v148 = v142 * w1i;
    let v149 = v107.mul_sube(w1r, v148);
    let v150 = v142 * w1r;
    let v151 = v107.mul_adde(w1i, v150);
    let v152 = v35 * k[8];
    let v153 = v39.nmul_sube(k[5], v152);
    let v154 = v31.mul_adde(k[9], v153);
    let v155 = v27.mul_adde(k[7], v154);
    let v156 = v23.mul_adde(k[6], v155);
    let v157 = v56 + v156;
    let v158 = v56 - v156;
    let v159 = v158 * w9i;
    let v160 = v115.mul_sube(w9r, v159);
    let v161 = v158 * w9r;
    let v162 = v115.mul_adde(w9i, v161);
    let v163 = v157 * w2i;
    let v164 = v114.mul_sube(w2r, v163);
    let v165 = v157 * w2r;
    let v166 = v114.mul_adde(w2i, v165);
    let v167 = v35 * k[9];
    let v168 = v39.nmul_adde(k[7], v167);
    let v169 = v31.mul_adde(k[5], v168);
    let v170 = v27.nmul_adde(k[6], v169);
    let v171 = v23.nmul_adde(k[8], v170);
    let v172 = v61 + v171;
    let v173 = v61 - v171;
    let v174 = v173 * w8i;
    let v175 = v122.mul_sube(w8r, v174);
    let v176 = v173 * w8r;
    let v177 = v122.mul_adde(w8i, v176);
    let v178 = v172 * w3i;
    let v179 = v121.mul_sube(w3r, v178);
    let v180 = v172 * w3r;
    let v181 = v121.mul_adde(w3i, v180);
    let v182 = v35 * k[7];
    let v183 = v39.nmul_adde(k[8], v182);
    let v184 = v31.nmul_adde(k[6], v183);
    let v185 = v27.nmul_adde(k[9], v184);
    let v186 = v23.mul_adde(k[5], v185);
    let v187 = v35 * k[6];
    let v188 = v39.nmul_adde(k[9], v187);
    let v189 = v31.nmul_adde(k[8], v188);
    let v190 = v27.mul_adde(k[5], v189);
    let v191 = v23.nmul_adde(k[7], v190);
    let v192 = v71 + v191;
    let v193 = v71 - v191;
    let v194 = v193 * w6i;
    let v195 = v134.mul_sube(w6r, v194);
    let v196 = v193 * w6r;
    let v197 = v134.mul_adde(w6i, v196);
    let v198 = v192 * w5i;
    let v199 = v133.mul_sube(w5r, v198);
    let v200 = v192 * w5r;
    let v201 = v133.mul_adde(w5i, v200);
    let v202 = v70 + v186;
    let v203 = v70 - v186;
    let v204 = v203 * w7i;
    let v205 = v136.mul_sube(w7r, v204);
    let v206 = v203 * w7r;
    let v207 = v136.mul_adde(w7i, v206);
    let v208 = v202 * w4i;
    let v209 = v135.mul_sube(w4r, v208);
    let v210 = v202 * w4r;
    let v211 = v135.mul_adde(w4i, v210);
    [C::from_parts(v76, v46), C::from_parts(v149, v151), C::from_parts(v164, v166), C::from_parts(v179, v181), C::from_parts(v209, v211), C::from_parts(v199, v201), C::from_parts(v195, v197), C::from_parts(v205, v207), C::from_parts(v175, v177), C::from_parts(v160, v162), C::from_parts(v145, v147)]
}

/// The constants of [`tdft11`], splatted, from the stage's `5` roots `(cos, +sin)(2 pi k / 11)` and the rotation sign.
///
/// # Safety
///
/// `roots` points to those roots (unread for radix 8).
#[inline(always)]
pub unsafe fn tk11<C: ComplexVector>(roots: *const Complex<RealElement<C>>, sign: C::Real) -> [C::Real; 10] {
    unsafe {
        [
            C::Real::splat((*roots.add(0)).re),
            C::Real::splat((*roots.add(1)).re),
            -C::Real::splat((*roots.add(2)).re),
            -C::Real::splat((*roots.add(3)).re),
            -C::Real::splat((*roots.add(4)).re),
            C::Real::splat((*roots.add(1)).im).mul_sign(sign),
            C::Real::splat((*roots.add(0)).im).mul_sign(sign),
            C::Real::splat((*roots.add(2)).im).mul_sign(sign),
            C::Real::splat((*roots.add(3)).im).mul_sign(sign),
            C::Real::splat((*roots.add(4)).im).mul_sign(sign),
        ]
    }
}

/// `N = 11`: 150 real-vector ops, 10 constants ([`sk11`]).
#[inline(always)]
pub fn sdft11<C: ComplexVector>(a: [C; 11], k: &[C::Real; 10]) -> [C; 11] {
    let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = a7.re();
    let v15 = a7.im();
    let v16 = a8.re();
    let v17 = a8.im();
    let v18 = a9.re();
    let v19 = a9.im();
    let v20 = a10.re();
    let v21 = a10.im();
    let v22 = v6 + v16;
    let v23 = v6 - v16;
    let v24 = v10 - v12;
    let v25 = v10 + v12;
    let v26 = v2 + v20;
    let v27 = v2 - v20;
    let v28 = v11 - v13;
    let v29 = v11 + v13;
    let v30 = v7 + v17;
    let v31 = v7 - v17;
    let v32 = v26.nmul_adde(k[4], v0);
    let v33 = v4 - v18;
    let v34 = v4 + v18;
    let v35 = v34.mul_adde(k[0], v32);
    let v36 = v22.nmul_adde(k[3], v35);
    let v37 = v8 + v14;
    let v38 = v8 - v14;
    let v39 = v37.mul_adde(k[1], v36);
    let v40 = v25.nmul_adde(k[2], v39);
    let v41 = v9 - v15;
    let v42 = v9 + v15;
    let v43 = v26.mul_adde(k[0], v0);
    let v44 = v34.mul_adde(k[1], v43);
    let v45 = v22.nmul_adde(k[2], v44);
    let v46 = v37.nmul_adde(k[3], v45);
    let v47 = v25.nmul_adde(k[4], v46);
    let v48 = v26.nmul_adde(k[2], v0);
    let v49 = v34.nmul_adde(k[4], v48);
    let v50 = v22.mul_adde(k[1], v49);
    let v51 = v37.mul_adde(k[0], v50);
    let v52 = v25.nmul_adde(k[3], v51);
    let v53 = v33 * k[9];
    let v54 = v27.nmul_adde(k[7], v53);
    let v55 = v23.mul_adde(k[5], v54);
    let v56 = v38.nmul_adde(k[6], v55);
    let v57 = v24.nmul_adde(k[8], v56);
    let v58 = v26.mul_adde(k[1], v0);
    let v59 = v34.nmul_adde(k[3], v58);
    let v60 = v22.nmul_adde(k[4], v59);
    let v61 = v37.nmul_adde(k[2], v60);
    let v62 = v25.mul_adde(k[0], v61);
    let v63 = v0 + v26;
    let v64 = v26.nmul_adde(k[3], v0);
    let v65 = v34 + v63;
    let v66 = v34.nmul_adde(k[2], v64);
    let v67 = v22.mul_adde(k[0], v66);
    let v68 = v22 + v65;
    let v69 = v37 + v68;
    let v70 = v25 + v69;
    let v71 = v37.nmul_adde(k[4], v67);
    let v72 = v25.mul_adde(k[1], v71);
    let v73 = v33 * k[8];
    let v74 = v27.nmul_sube(k[5], v73);
    let v75 = v23.mul_adde(k[9], v74);
    let v76 = v38.mul_adde(k[7], v75);
    let v77 = v24.mul_adde(k[6], v76);
    let v78 = v5 - v19;
    let v79 = v5 + v19;
    let v80 = v3 + v21;
    let v81 = v3 - v21;
    let v82 = v78 * k[9];
    let v83 = v81.mul_sube(k[7], v82);
    let v84 = v31.nmul_adde(k[5], v83);
    let v85 = v41.mul_adde(k[6], v84);
    let v86 = v28.mul_adde(k[8], v85);
    let v87 = v52 - v86;
    let v88 = v52 + v86;
    let v89 = v78 * k[6];
    let v90 = v81.mul_sube(k[9], v89);
    let v91 = v31.mul_adde(k[8], v90);
    let v92 = v41.nmul_adde(k[5], v91);
    let v93 = v28.mul_adde(k[7], v92);
    let v94 = v40 - v93;
    let v95 = v40 + v93;
    let v96 = v78 * k[5];
    let v97 = v81.mul_adde(k[6], v96);
    let v98 = v31.mul_adde(k[7], v97);
    let v99 = v41.mul_adde(k[8], v98);
    let v100 = v28.mul_adde(k[9], v99);
    let v101 = v47 + v100;
    let v102 = v47 - v100;
    let v103 = v80.nmul_adde(k[3], v1);
    let v104 = v79.nmul_adde(k[2], v103);
    let v105 = v30.mul_adde(k[0], v104);
    let v106 = v42.nmul_adde(k[4], v105);
    let v107 = v29.mul_adde(k[1], v106);
    let v108 = v80.mul_adde(k[1], v1);
    let v109 = v79.nmul_adde(k[3], v108);
    let v110 = v30.nmul_adde(k[4], v109);
    let v111 = v42.nmul_adde(k[2], v110);
    let v112 = v29.mul_adde(k[0], v111);
    let v113 = v112 - v77;
    let v114 = v112 + v77;
    let v115 = v78 * k[7];
    let v116 = v78 * k[8];
    let v117 = v81.mul_adde(k[5], v116);
    let v118 = v81.mul_sube(k[8], v115);
    let v119 = v31.mul_adde(k[6], v118);
    let v120 = v31.nmul_adde(k[9], v117);
    let v121 = v41.nmul_adde(k[7], v120);
    let v122 = v41.mul_adde(k[9], v119);
    let v123 = v28.nmul_adde(k[5], v122);
    let v124 = v28.nmul_adde(k[6], v121);
    let v125 = v62 + v124;
    let v126 = v62 - v124;
    let v127 = v72 + v123;
    let v128 = v72 - v123;
    let v129 = v33 * k[5];
    let v130 = v27.nmul_sube(k[6], v129);
    let v131 = v23.nmul_adde(k[7], v130);
    let v132 = v38.nmul_adde(k[8], v131);
    let v133 = v24.nmul_adde(k[9], v132);
    let v134 = v80.nmul_adde(k[2], v1);
    let v135 = v79.nmul_adde(k[4], v134);
    let v136 = v30.mul_adde(k[1], v135);
    let v137 = v42.mul_adde(k[0], v136);
    let v138 = v29.nmul_adde(k[3], v137);
    let v139 = v138 - v57;
    let v140 = v138 + v57;
    let v141 = v1 + v80;
    let v142 = v79 + v141;
    let v143 = v30 + v142;
    let v144 = v42 + v143;
    let v145 = v29 + v144;
    let v146 = v80.mul_adde(k[0], v1);
    let v147 = v80.nmul_adde(k[4], v1);
    let v148 = v79.mul_adde(k[0], v147);
    let v149 = v79.mul_adde(k[1], v146);
    let v150 = v30.nmul_adde(k[2], v149);
    let v151 = v30.nmul_adde(k[3], v148);
    let v152 = v42.nmul_adde(k[3], v150);
    let v153 = v42.mul_adde(k[1], v151);
    let v154 = v29.nmul_adde(k[2], v153);
    let v155 = v29.nmul_adde(k[4], v152);
    let v156 = v155 + v133;
    let v157 = v155 - v133;
    let v158 = v33 * k[6];
    let v159 = v27.nmul_adde(k[9], v158);
    let v160 = v23.nmul_adde(k[8], v159);
    let v161 = v38.mul_adde(k[5], v160);
    let v162 = v33 * k[7];
    let v163 = v27.nmul_adde(k[8], v162);
    let v164 = v23.nmul_adde(k[6], v163);
    let v165 = v38.nmul_adde(k[9], v164);
    let v166 = v24.nmul_adde(k[7], v161);
    let v167 = v24.mul_adde(k[5], v165);
    let v168 = v107 + v167;
    let v169 = v107 - v167;
    let v170 = v154 + v166;
    let v171 = v154 - v166;
    [C::from_parts(v70, v145), C::from_parts(v101, v156), C::from_parts(v125, v114), C::from_parts(v88, v140), C::from_parts(v127, v168), C::from_parts(v95, v170), C::from_parts(v94, v171), C::from_parts(v128, v169), C::from_parts(v87, v139), C::from_parts(v126, v113), C::from_parts(v102, v157)]
}

/// The constants of [`sdft11`], splatted, from the stage's `5` roots `(cos, +sin)(2 pi k / 11)` and the rotation sign.
///
/// # Safety
///
/// `roots` points to those roots (unread for radix 8).
#[inline(always)]
pub unsafe fn sk11<C: ComplexVector>(roots: *const Complex<RealElement<C>>, sign: C::Real) -> [C::Real; 10] {
    unsafe {
        [
            C::Real::splat((*roots.add(0)).re),
            C::Real::splat((*roots.add(1)).re),
            -C::Real::splat((*roots.add(2)).re),
            -C::Real::splat((*roots.add(3)).re),
            -C::Real::splat((*roots.add(4)).re),
            C::Real::splat((*roots.add(1)).im).mul_sign(sign),
            C::Real::splat((*roots.add(0)).im).mul_sign(sign),
            C::Real::splat((*roots.add(2)).im).mul_sign(sign),
            C::Real::splat((*roots.add(3)).im).mul_sign(sign),
            C::Real::splat((*roots.add(4)).im).mul_sign(sign),
        ]
    }
}

/// Radix 13, DIF-twiddled: 252 real-vector ops (48 of them the twiddles), 12 constants ([`tk13`]).
#[inline(always)]
pub fn tdft13<C: ComplexVector>(a: [C; 13], w: &[C; 12], k: &[C::Real; 12]) -> [C; 13] {
    let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12] = a;
    let (w1r, w1i) = (w[0].re(), w[0].im());
    let (w2r, w2i) = (w[1].re(), w[1].im());
    let (w3r, w3i) = (w[2].re(), w[2].im());
    let (w4r, w4i) = (w[3].re(), w[3].im());
    let (w5r, w5i) = (w[4].re(), w[4].im());
    let (w6r, w6i) = (w[5].re(), w[5].im());
    let (w7r, w7i) = (w[6].re(), w[6].im());
    let (w8r, w8i) = (w[7].re(), w[7].im());
    let (w9r, w9i) = (w[8].re(), w[8].im());
    let (w10r, w10i) = (w[9].re(), w[9].im());
    let (w11r, w11i) = (w[10].re(), w[10].im());
    let (w12r, w12i) = (w[11].re(), w[11].im());
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = a7.re();
    let v15 = a7.im();
    let v16 = a8.re();
    let v17 = a8.im();
    let v18 = a9.re();
    let v19 = a9.im();
    let v20 = a10.re();
    let v21 = a10.im();
    let v22 = a11.re();
    let v23 = a11.im();
    let v24 = a12.re();
    let v25 = a12.im();
    let v26 = v12 + v14;
    let v27 = v12 - v14;
    let v28 = v13 + v15;
    let v29 = v13 - v15;
    let v30 = v10 + v16;
    let v31 = v10 - v16;
    let v32 = v11 + v17;
    let v33 = v11 - v17;
    let v34 = v8 + v18;
    let v35 = v8 - v18;
    let v36 = v9 + v19;
    let v37 = v9 - v19;
    let v38 = v6 + v20;
    let v39 = v6 - v20;
    let v40 = v7 + v21;
    let v41 = v7 - v21;
    let v42 = v4 + v22;
    let v43 = v4 - v22;
    let v44 = v5 + v23;
    let v45 = v5 - v23;
    let v46 = v2 + v24;
    let v47 = v2 - v24;
    let v48 = v3 + v25;
    let v49 = v3 - v25;
    let v50 = v1 + v48;
    let v51 = v44 + v50;
    let v52 = v40 + v51;
    let v53 = v36 + v52;
    let v54 = v32 + v53;
    let v55 = v28 + v54;
    let v56 = v48.mul_adde(k[0], v1);
    let v57 = v44.mul_adde(k[1], v56);
    let v58 = v40.mul_adde(k[2], v57);
    let v59 = v36.nmul_adde(k[3], v58);
    let v60 = v32.nmul_adde(k[4], v59);
    let v61 = v28.nmul_adde(k[5], v60);
    let v62 = v48.mul_adde(k[1], v1);
    let v63 = v44.nmul_adde(k[3], v62);
    let v64 = v40.nmul_adde(k[5], v63);
    let v65 = v36.nmul_adde(k[4], v64);
    let v66 = v32.mul_adde(k[2], v65);
    let v67 = v28.mul_adde(k[0], v66);
    let v68 = v48.mul_adde(k[2], v1);
    let v69 = v44.nmul_adde(k[5], v68);
    let v70 = v40.nmul_adde(k[3], v69);
    let v71 = v36.mul_adde(k[0], v70);
    let v72 = v32.mul_adde(k[1], v71);
    let v73 = v28.nmul_adde(k[4], v72);
    let v74 = v48.nmul_adde(k[3], v1);
    let v75 = v44.nmul_adde(k[4], v74);
    let v76 = v40.mul_adde(k[0], v75);
    let v77 = v36.mul_adde(k[2], v76);
    let v78 = v32.nmul_adde(k[5], v77);
    let v79 = v28.mul_adde(k[1], v78);
    let v80 = v48.nmul_adde(k[4], v1);
    let v81 = v48.nmul_adde(k[5], v1);
    let v82 = v44.mul_adde(k[0], v81);
    let v83 = v44.mul_adde(k[2], v80);
    let v84 = v40.mul_adde(k[1], v83);
    let v85 = v40.nmul_adde(k[4], v82);
    let v86 = v36.mul_adde(k[1], v85);
    let v87 = v36.nmul_adde(k[5], v84);
    let v88 = v32.mul_adde(k[0], v87);
    let v89 = v32.nmul_adde(k[3], v86);
    let v90 = v28.mul_adde(k[2], v89);
    let v91 = v28.nmul_adde(k[3], v88);
    let v92 = v0 + v46;
    let v93 = v42 + v92;
    let v94 = v38 + v93;
    let v95 = v34 + v94;
    let v96 = v30 + v95;
    let v97 = v26 + v96;
    let v98 = v46.mul_adde(k[0], v0);
    let v99 = v42.mul_adde(k[1], v98);
    let v100 = v38.mul_adde(k[2], v99);
    let v101 = v34.nmul_adde(k[3], v100);
    let v102 = v30.nmul_adde(k[4], v101);
    let v103 = v26.nmul_adde(k[5], v102);
    let v104 = v46.mul_adde(k[1], v0);
    let v105 = v42.nmul_adde(k[3], v104);
    let v106 = v38.nmul_adde(k[5], v105);
    let v107 = v34.nmul_adde(k[4], v106);
    let v108 = v30.mul_adde(k[2], v107);
    let v109 = v26.mul_adde(k[0], v108);
    let v110 = v46.mul_adde(k[2], v0);
    let v111 = v42.nmul_adde(k[5], v110);
    let v112 = v38.nmul_adde(k[3], v111);
    let v113 = v34.mul_adde(k[0], v112);
    let v114 = v30.mul_adde(k[1], v113);
    let v115 = v26.nmul_adde(k[4], v114);
    let v116 = v46.nmul_adde(k[3], v0);
    let v117 = v42.nmul_adde(k[4], v116);
    let v118 = v38.mul_adde(k[0], v117);
    let v119 = v34.mul_adde(k[2], v118);
    let v120 = v30.nmul_adde(k[5], v119);
    let v121 = v26.mul_adde(k[1], v120);
    let v122 = v46.nmul_adde(k[4], v0);
    let v123 = v46.nmul_adde(k[5], v0);
    let v124 = v42.mul_adde(k[0], v123);
    let v125 = v42.mul_adde(k[2], v122);
    let v126 = v38.mul_adde(k[1], v125);
    let v127 = v38.nmul_adde(k[4], v124);
    let v128 = v34.mul_adde(k[1], v127);
    let v129 = v34.nmul_adde(k[5], v126);
    let v130 = v30.mul_adde(k[0], v129);
    let v131 = v30.nmul_adde(k[3], v128);
    let v132 = v26.mul_adde(k[2], v131);
    let v133 = v26.nmul_adde(k[3], v130);
    let v134 = v45 * k[6];
    let v135 = v49.mul_adde(k[7], v134);
    let v136 = v41.mul_adde(k[8], v135);
    let v137 = v37.mul_adde(k[9], v136);
    let v138 = v33.mul_adde(k[10], v137);
    let v139 = v29.mul_adde(k[11], v138);
    let v140 = v103 + v139;
    let v141 = v103 - v139;
    let v142 = v45 * k[9];
    let v143 = v49.mul_adde(k[6], v142);
    let v144 = v41.mul_adde(k[11], v143);
    let v145 = v37.nmul_adde(k[10], v144);
    let v146 = v33.nmul_adde(k[8], v145);
    let v147 = v29.nmul_adde(k[7], v146);
    let v148 = v109 + v147;
    let v149 = v109 - v147;
    let v150 = v45 * k[11];
    let v151 = v49.mul_adde(k[8], v150);
    let v152 = v41.nmul_adde(k[9], v151);
    let v153 = v37.nmul_adde(k[7], v152);
    let v154 = v33.mul_adde(k[6], v153);
    let v155 = v29.mul_adde(k[10], v154);
    let v156 = v115 + v155;
    let v157 = v115 - v155;
    let v158 = v45 * k[10];
    let v159 = v49.mul_sube(k[9], v158);
    let v160 = v41.nmul_adde(k[7], v159);
    let v161 = v37.mul_adde(k[8], v160);
    let v162 = v33.nmul_adde(k[11], v161);
    let v163 = v29.nmul_adde(k[6], v162);
    let v164 = v121 + v163;
    let v165 = v121 - v163;
    let v166 = v45 * k[8];
    let v167 = v49.mul_sube(k[10], v166);
    let v168 = v41.mul_adde(k[6], v167);
    let v169 = v37.nmul_adde(k[11], v168);
    let v170 = v33.nmul_adde(k[7], v169);
    let v171 = v29.mul_adde(k[9], v170);
    let v172 = v45 * k[7];
    let v173 = v49.mul_sube(k[11], v172);
    let v174 = v41.mul_adde(k[10], v173);
    let v175 = v37.nmul_adde(k[6], v174);
    let v176 = v33.mul_adde(k[9], v175);
    let v177 = v29.nmul_adde(k[8], v176);
    let v178 = v132 + v177;
    let v179 = v132 - v177;
    let v180 = v133 + v171;
    let v181 = v133 - v171;
    let v182 = v43 * k[6];
    let v183 = v47.nmul_sube(k[7], v182);
    let v184 = v39.nmul_adde(k[8], v183);
    let v185 = v35.nmul_adde(k[9], v184);
    let v186 = v31.nmul_adde(k[10], v185);
    let v187 = v27.nmul_adde(k[11], v186);
    let v188 = v61 + v187;
    let v189 = v61 - v187;
    let v190 = v189 * w12i;
    let v191 = v141.mul_sube(w12r, v190);
    let v192 = v189 * w12r;
    let v193 = v141.mul_adde(w12i, v192);
    let v194 = v188 * w1i;
    let v195 = v140.mul_sube(w1r, v194);
    let v196 = v188 * w1r;
    let v197 = v140.mul_adde(w1i, v196);
    let v198 = v43 * k[9];
    let v199 = v47.nmul_sube(k[6], v198);
    let v200 = v39.nmul_adde(k[11], v199);
    let v201 = v35.mul_adde(k[10], v200);
    let v202 = v31.mul_adde(k[8], v201);
    let v203 = v27.mul_adde(k[7], v202);
    let v204 = v67 + v203;
    let v205 = v67 - v203;
    let v206 = v205 * w11i;
    let v207 = v149.mul_sube(w11r, v206);
    let v208 = v205 * w11r;
    let v209 = v149.mul_adde(w11i, v208);
    let v210 = v204 * w2i;
    let v211 = v148.mul_sube(w2r, v210);
    let v212 = v204 * w2r;
    let v213 = v148.mul_adde(w2i, v212);
    let v214 = v43 * k[11];
    let v215 = v47.nmul_sube(k[8], v214);
    let v216 = v39.mul_adde(k[9], v215);
    let v217 = v35.mul_adde(k[7], v216);
    let v218 = v31.nmul_adde(k[6], v217);
    let v219 = v27.nmul_adde(k[10], v218);
    let v220 = v73 + v219;
    let v221 = v73 - v219;
    let v222 = v221 * w10i;
    let v223 = v157.mul_sube(w10r, v222);
    let v224 = v221 * w10r;
    let v225 = v157.mul_adde(w10i, v224);
    let v226 = v220 * w3i;
    let v227 = v156.mul_sube(w3r, v226);
    let v228 = v220 * w3r;
    let v229 = v156.mul_adde(w3i, v228);
    let v230 = v43 * k[10];
    let v231 = v47.nmul_adde(k[9], v230);
    let v232 = v39.mul_adde(k[7], v231);
    let v233 = v35.nmul_adde(k[8], v232);
    let v234 = v31.mul_adde(k[11], v233);
    let v235 = v27.mul_adde(k[6], v234);
    let v236 = v79 + v235;
    let v237 = v79 - v235;
    let v238 = v237 * w9i;
    let v239 = v165.mul_sube(w9r, v238);
    let v240 = v237 * w9r;
    let v241 = v165.mul_adde(w9i, v240);
    let v242 = v236 * w4i;
    let v243 = v164.mul_sube(w4r, v242);
    let v244 = v236 * w4r;
    let v245 = v164.mul_adde(w4i, v244);
    let v246 = v43 * k[8];
    let v247 = v47.nmul_adde(k[10], v246);
    let v248 = v39.nmul_adde(k[6], v247);
    let v249 = v35.mul_adde(k[11], v248);
    let v250 = v31.mul_adde(k[7], v249);
    let v251 = v27.nmul_adde(k[9], v250);
    let v252 = v43 * k[7];
    let v253 = v47.nmul_adde(k[11], v252);
    let v254 = v39.nmul_adde(k[10], v253);
    let v255 = v35.mul_adde(k[6], v254);
    let v256 = v31.nmul_adde(k[9], v255);
    let v257 = v27.mul_adde(k[8], v256);
    let v258 = v90 + v257;
    let v259 = v90 - v257;
    let v260 = v259 * w7i;
    let v261 = v179.mul_sube(w7r, v260);
    let v262 = v259 * w7r;
    let v263 = v179.mul_adde(w7i, v262);
    let v264 = v258 * w6i;
    let v265 = v178.mul_sube(w6r, v264);
    let v266 = v258 * w6r;
    let v267 = v178.mul_adde(w6i, v266);
    let v268 = v91 + v251;
    let v269 = v91 - v251;
    let v270 = v269 * w8i;
    let v271 = v181.mul_sube(w8r, v270);
    let v272 = v269 * w8r;
    let v273 = v181.mul_adde(w8i, v272);
    let v274 = v268 * w5i;
    let v275 = v180.mul_sube(w5r, v274);
    let v276 = v268 * w5r;
    let v277 = v180.mul_adde(w5i, v276);
    [C::from_parts(v97, v55), C::from_parts(v195, v197), C::from_parts(v211, v213), C::from_parts(v227, v229), C::from_parts(v243, v245), C::from_parts(v275, v277), C::from_parts(v265, v267), C::from_parts(v261, v263), C::from_parts(v271, v273), C::from_parts(v239, v241), C::from_parts(v223, v225), C::from_parts(v207, v209), C::from_parts(v191, v193)]
}

/// The constants of [`tdft13`], splatted, from the stage's `6` roots `(cos, +sin)(2 pi k / 13)` and the rotation sign.
///
/// # Safety
///
/// `roots` points to those roots (unread for radix 8).
#[inline(always)]
pub unsafe fn tk13<C: ComplexVector>(roots: *const Complex<RealElement<C>>, sign: C::Real) -> [C::Real; 12] {
    unsafe {
        [
            C::Real::splat((*roots.add(0)).re),
            C::Real::splat((*roots.add(1)).re),
            C::Real::splat((*roots.add(2)).re),
            -C::Real::splat((*roots.add(3)).re),
            -C::Real::splat((*roots.add(4)).re),
            -C::Real::splat((*roots.add(5)).re),
            C::Real::splat((*roots.add(1)).im).mul_sign(sign),
            C::Real::splat((*roots.add(0)).im).mul_sign(sign),
            C::Real::splat((*roots.add(2)).im).mul_sign(sign),
            C::Real::splat((*roots.add(3)).im).mul_sign(sign),
            C::Real::splat((*roots.add(4)).im).mul_sign(sign),
            C::Real::splat((*roots.add(5)).im).mul_sign(sign),
        ]
    }
}

/// `N = 13`: 204 real-vector ops, 12 constants ([`sk13`]).
#[inline(always)]
pub fn sdft13<C: ComplexVector>(a: [C; 13], k: &[C::Real; 12]) -> [C; 13] {
    let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12] = a;
    let v0 = a0.re();
    let v1 = a0.im();
    let v2 = a1.re();
    let v3 = a1.im();
    let v4 = a2.re();
    let v5 = a2.im();
    let v6 = a3.re();
    let v7 = a3.im();
    let v8 = a4.re();
    let v9 = a4.im();
    let v10 = a5.re();
    let v11 = a5.im();
    let v12 = a6.re();
    let v13 = a6.im();
    let v14 = a7.re();
    let v15 = a7.im();
    let v16 = a8.re();
    let v17 = a8.im();
    let v18 = a9.re();
    let v19 = a9.im();
    let v20 = a10.re();
    let v21 = a10.im();
    let v22 = a11.re();
    let v23 = a11.im();
    let v24 = a12.re();
    let v25 = a12.im();
    let v26 = v12 + v14;
    let v27 = v12 - v14;
    let v28 = v13 + v15;
    let v29 = v13 - v15;
    let v30 = v10 + v16;
    let v31 = v10 - v16;
    let v32 = v11 + v17;
    let v33 = v11 - v17;
    let v34 = v8 + v18;
    let v35 = v8 - v18;
    let v36 = v9 + v19;
    let v37 = v9 - v19;
    let v38 = v6 + v20;
    let v39 = v6 - v20;
    let v40 = v7 + v21;
    let v41 = v7 - v21;
    let v42 = v4 + v22;
    let v43 = v4 - v22;
    let v44 = v5 + v23;
    let v45 = v5 - v23;
    let v46 = v2 + v24;
    let v47 = v2 - v24;
    let v48 = v3 + v25;
    let v49 = v3 - v25;
    let v50 = v0 + v46;
    let v51 = v42 + v50;
    let v52 = v38 + v51;
    let v53 = v34 + v52;
    let v54 = v30 + v53;
    let v55 = v26 + v54;
    let v56 = v1 + v48;
    let v57 = v44 + v56;
    let v58 = v40 + v57;
    let v59 = v36 + v58;
    let v60 = v32 + v59;
    let v61 = v28 + v60;
    let v62 = v46.mul_adde(k[0], v0);
    let v63 = v42.mul_adde(k[1], v62);
    let v64 = v38.mul_adde(k[2], v63);
    let v65 = v34.nmul_adde(k[3], v64);
    let v66 = v30.nmul_adde(k[4], v65);
    let v67 = v26.nmul_adde(k[5], v66);
    let v68 = v45 * k[6];
    let v69 = v49.mul_adde(k[7], v68);
    let v70 = v41.mul_adde(k[8], v69);
    let v71 = v37.mul_adde(k[9], v70);
    let v72 = v33.mul_adde(k[10], v71);
    let v73 = v29.mul_adde(k[11], v72);
    let v74 = v67 + v73;
    let v75 = v67 - v73;
    let v76 = v48.mul_adde(k[0], v1);
    let v77 = v44.mul_adde(k[1], v76);
    let v78 = v40.mul_adde(k[2], v77);
    let v79 = v36.nmul_adde(k[3], v78);
    let v80 = v32.nmul_adde(k[4], v79);
    let v81 = v28.nmul_adde(k[5], v80);
    let v82 = v43 * k[6];
    let v83 = v47.nmul_sube(k[7], v82);
    let v84 = v39.nmul_adde(k[8], v83);
    let v85 = v35.nmul_adde(k[9], v84);
    let v86 = v31.nmul_adde(k[10], v85);
    let v87 = v27.nmul_adde(k[11], v86);
    let v88 = v81 + v87;
    let v89 = v81 - v87;
    let v90 = v46.mul_adde(k[1], v0);
    let v91 = v42.nmul_adde(k[3], v90);
    let v92 = v38.nmul_adde(k[5], v91);
    let v93 = v34.nmul_adde(k[4], v92);
    let v94 = v30.mul_adde(k[2], v93);
    let v95 = v26.mul_adde(k[0], v94);
    let v96 = v45 * k[9];
    let v97 = v49.mul_adde(k[6], v96);
    let v98 = v41.mul_adde(k[11], v97);
    let v99 = v37.nmul_adde(k[10], v98);
    let v100 = v33.nmul_adde(k[8], v99);
    let v101 = v29.nmul_adde(k[7], v100);
    let v102 = v95 + v101;
    let v103 = v95 - v101;
    let v104 = v48.mul_adde(k[1], v1);
    let v105 = v44.nmul_adde(k[3], v104);
    let v106 = v40.nmul_adde(k[5], v105);
    let v107 = v36.nmul_adde(k[4], v106);
    let v108 = v32.mul_adde(k[2], v107);
    let v109 = v28.mul_adde(k[0], v108);
    let v110 = v43 * k[9];
    let v111 = v47.nmul_sube(k[6], v110);
    let v112 = v39.nmul_adde(k[11], v111);
    let v113 = v35.mul_adde(k[10], v112);
    let v114 = v31.mul_adde(k[8], v113);
    let v115 = v27.mul_adde(k[7], v114);
    let v116 = v109 + v115;
    let v117 = v109 - v115;
    let v118 = v46.mul_adde(k[2], v0);
    let v119 = v42.nmul_adde(k[5], v118);
    let v120 = v38.nmul_adde(k[3], v119);
    let v121 = v34.mul_adde(k[0], v120);
    let v122 = v30.mul_adde(k[1], v121);
    let v123 = v26.nmul_adde(k[4], v122);
    let v124 = v45 * k[11];
    let v125 = v49.mul_adde(k[8], v124);
    let v126 = v41.nmul_adde(k[9], v125);
    let v127 = v37.nmul_adde(k[7], v126);
    let v128 = v33.mul_adde(k[6], v127);
    let v129 = v29.mul_adde(k[10], v128);
    let v130 = v123 + v129;
    let v131 = v123 - v129;
    let v132 = v48.mul_adde(k[2], v1);
    let v133 = v44.nmul_adde(k[5], v132);
    let v134 = v40.nmul_adde(k[3], v133);
    let v135 = v36.mul_adde(k[0], v134);
    let v136 = v32.mul_adde(k[1], v135);
    let v137 = v28.nmul_adde(k[4], v136);
    let v138 = v43 * k[11];
    let v139 = v47.nmul_sube(k[8], v138);
    let v140 = v39.mul_adde(k[9], v139);
    let v141 = v35.mul_adde(k[7], v140);
    let v142 = v31.nmul_adde(k[6], v141);
    let v143 = v27.nmul_adde(k[10], v142);
    let v144 = v137 + v143;
    let v145 = v137 - v143;
    let v146 = v46.nmul_adde(k[3], v0);
    let v147 = v42.nmul_adde(k[4], v146);
    let v148 = v38.mul_adde(k[0], v147);
    let v149 = v34.mul_adde(k[2], v148);
    let v150 = v30.nmul_adde(k[5], v149);
    let v151 = v26.mul_adde(k[1], v150);
    let v152 = v45 * k[10];
    let v153 = v49.mul_sube(k[9], v152);
    let v154 = v41.nmul_adde(k[7], v153);
    let v155 = v37.mul_adde(k[8], v154);
    let v156 = v33.nmul_adde(k[11], v155);
    let v157 = v29.nmul_adde(k[6], v156);
    let v158 = v151 + v157;
    let v159 = v151 - v157;
    let v160 = v48.nmul_adde(k[3], v1);
    let v161 = v44.nmul_adde(k[4], v160);
    let v162 = v40.mul_adde(k[0], v161);
    let v163 = v36.mul_adde(k[2], v162);
    let v164 = v32.nmul_adde(k[5], v163);
    let v165 = v28.mul_adde(k[1], v164);
    let v166 = v43 * k[10];
    let v167 = v47.nmul_adde(k[9], v166);
    let v168 = v39.mul_adde(k[7], v167);
    let v169 = v35.nmul_adde(k[8], v168);
    let v170 = v31.mul_adde(k[11], v169);
    let v171 = v27.mul_adde(k[6], v170);
    let v172 = v165 + v171;
    let v173 = v165 - v171;
    let v174 = v46.nmul_adde(k[4], v0);
    let v175 = v42.mul_adde(k[2], v174);
    let v176 = v38.mul_adde(k[1], v175);
    let v177 = v34.nmul_adde(k[5], v176);
    let v178 = v30.mul_adde(k[0], v177);
    let v179 = v26.nmul_adde(k[3], v178);
    let v180 = v45 * k[8];
    let v181 = v49.mul_sube(k[10], v180);
    let v182 = v41.mul_adde(k[6], v181);
    let v183 = v37.nmul_adde(k[11], v182);
    let v184 = v33.nmul_adde(k[7], v183);
    let v185 = v29.mul_adde(k[9], v184);
    let v186 = v179 + v185;
    let v187 = v179 - v185;
    let v188 = v48.nmul_adde(k[4], v1);
    let v189 = v44.mul_adde(k[2], v188);
    let v190 = v40.mul_adde(k[1], v189);
    let v191 = v36.nmul_adde(k[5], v190);
    let v192 = v32.mul_adde(k[0], v191);
    let v193 = v28.nmul_adde(k[3], v192);
    let v194 = v43 * k[8];
    let v195 = v47.nmul_adde(k[10], v194);
    let v196 = v39.nmul_adde(k[6], v195);
    let v197 = v35.mul_adde(k[11], v196);
    let v198 = v31.mul_adde(k[7], v197);
    let v199 = v27.nmul_adde(k[9], v198);
    let v200 = v193 + v199;
    let v201 = v193 - v199;
    let v202 = v46.nmul_adde(k[5], v0);
    let v203 = v42.mul_adde(k[0], v202);
    let v204 = v38.nmul_adde(k[4], v203);
    let v205 = v34.mul_adde(k[1], v204);
    let v206 = v30.nmul_adde(k[3], v205);
    let v207 = v26.mul_adde(k[2], v206);
    let v208 = v45 * k[7];
    let v209 = v49.mul_sube(k[11], v208);
    let v210 = v41.mul_adde(k[10], v209);
    let v211 = v37.nmul_adde(k[6], v210);
    let v212 = v33.mul_adde(k[9], v211);
    let v213 = v29.nmul_adde(k[8], v212);
    let v214 = v207 + v213;
    let v215 = v207 - v213;
    let v216 = v48.nmul_adde(k[5], v1);
    let v217 = v44.mul_adde(k[0], v216);
    let v218 = v40.nmul_adde(k[4], v217);
    let v219 = v36.mul_adde(k[1], v218);
    let v220 = v32.nmul_adde(k[3], v219);
    let v221 = v28.mul_adde(k[2], v220);
    let v222 = v43 * k[7];
    let v223 = v47.nmul_adde(k[11], v222);
    let v224 = v39.nmul_adde(k[10], v223);
    let v225 = v35.mul_adde(k[6], v224);
    let v226 = v31.nmul_adde(k[9], v225);
    let v227 = v27.mul_adde(k[8], v226);
    let v228 = v221 + v227;
    let v229 = v221 - v227;
    [C::from_parts(v55, v61), C::from_parts(v74, v88), C::from_parts(v102, v116), C::from_parts(v130, v144), C::from_parts(v158, v172), C::from_parts(v186, v200), C::from_parts(v214, v228), C::from_parts(v215, v229), C::from_parts(v187, v201), C::from_parts(v159, v173), C::from_parts(v131, v145), C::from_parts(v103, v117), C::from_parts(v75, v89)]
}

/// The constants of [`sdft13`], splatted, from the stage's `6` roots `(cos, +sin)(2 pi k / 13)` and the rotation sign.
///
/// # Safety
///
/// `roots` points to those roots (unread for radix 8).
#[inline(always)]
pub unsafe fn sk13<C: ComplexVector>(roots: *const Complex<RealElement<C>>, sign: C::Real) -> [C::Real; 12] {
    unsafe {
        [
            C::Real::splat((*roots.add(0)).re),
            C::Real::splat((*roots.add(1)).re),
            C::Real::splat((*roots.add(2)).re),
            -C::Real::splat((*roots.add(3)).re),
            -C::Real::splat((*roots.add(4)).re),
            -C::Real::splat((*roots.add(5)).re),
            C::Real::splat((*roots.add(1)).im).mul_sign(sign),
            C::Real::splat((*roots.add(0)).im).mul_sign(sign),
            C::Real::splat((*roots.add(2)).im).mul_sign(sign),
            C::Real::splat((*roots.add(3)).im).mul_sign(sign),
            C::Real::splat((*roots.add(4)).im).mul_sign(sign),
            C::Real::splat((*roots.add(5)).im).mul_sign(sign),
        ]
    }
}
