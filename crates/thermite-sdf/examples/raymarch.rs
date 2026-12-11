//! A tiny sphere-tracing ray marcher for arbitrary `SDF<V, 3>` scenes.
//!
//! Here it renders the **2D Julia set as mountains**: a ground plane displaced
//! upward by the Julia field via [`Displacement`] (a displaced plane is a
//! heightfield), then gently perturbed by a second [`Displacement`] of 2D
//! value-noise fBM. Lighting is a single directional light with Lambertian shading
//! and soft self-shadows. Surface normals come straight from the library's
//! [`FiniteDiff`] wrapper, so the renderer needs nothing from a scene but `SDF`.
//! Swap the `main` scene for any `SDF<V, 3>`.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p thermite-sdf --example raymarch --release
//! ```
//!
//! It writes a PNG (`raymarch.png` by default, or the first CLI argument).

use rayon::prelude::*;
use thermite::math::policy::DefaultPolicy;
use thermite::prelude::*;
use thermite_geometry::soa::prim::{Vector2, Vector3};
use thermite_sdf::{Displacement, FiniteDiff, GradientSdf, HoskinsHash, Julia2D, LatticeHash, Plane3D, SDF};

/// We render one ray at a time, so a 1-lane scalar vector is the natural element
/// type: the exact same generic `SDF` code would run on `f32x8` if we batched
/// eight rays per `eval`. Everything below is written against `V: SdfVector`, never
/// a concrete backend.
type V = thermite::Vector<f32>;
type Vec3 = Vector3<V>;

#[inline]
fn vs(x: f32) -> V {
    V::splat(x)
}

#[inline]
fn v3(x: f32, y: f32, z: f32) -> Vec3 {
    Vector3::new([vs(x), vs(y), vs(z)])
}

/// Pull the (only) lane out of a scalar vector.
#[inline]
fn sc(x: V) -> f32 {
    x.extract::<0>()
}

// --- plain f32 vec3 helpers, used only for the camera and shading math ---------

type F3 = [f32; 3];

#[inline]
fn add(a: F3, b: F3) -> F3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub(a: F3, b: F3) -> F3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn muls(a: F3, s: f32) -> F3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: F3, b: F3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: F3, b: F3) -> F3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn norm(a: F3) -> F3 {
    muls(a, 1.0 / dot(a, a).sqrt())
}
#[inline]
fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}
#[inline]
fn mix(a: F3, b: F3, t: f32) -> F3 {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}
#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Elevation + slope mountain albedo: green lowlands -> forest -> rock, snow on
/// the high gentle ground, bare rock on steep faces. `height` is world-y (the
/// plain sits at 0, peaks reach ~0.8), and `slope` is 0 (flat) to 1 (vertical).
#[inline]
fn terrain_albedo(height: f32, slope: f32) -> F3 {
    let GRASS: F3 = [0.27, 0.60, 0.16].map(|x| x * 0.5);
    let FOREST: F3 = [0.16, 0.37, 0.11].map(|x| x * 0.5);
    let ROCK: F3 = [0.40, 0.35, 0.30];
    let SNOW: F3 = [0.92, 0.94, 0.98];

    //return [0.0, 0.0, 1.0];

    let mut col = mix(GRASS, FOREST, smoothstep(0.04, 0.18, height));
    col = mix(col, ROCK, smoothstep(0.22, 0.42, height));
    // snow caps high, gentle ground and slides off anything steep
    let snow = smoothstep(0.50, 0.66, height) * (1.0 - smoothstep(0.40, 0.65, slope));
    col = mix(col, SNOW, snow);
    // steep faces above the grass line are bare rock
    col = mix(
        col,
        ROCK,
        smoothstep(0.55, 0.80, slope) * smoothstep(0.08, 0.22, height),
    );
    col
}

// --- 2D value-noise fBM, built from the library's lattice hash -----------------

/// One octave of 2D value noise in `[0, 1)`: bilinearly interpolate the library's
/// per-cell lattice hash, with smoothstep weights for a C1-smooth field.
#[inline]
fn value_noise(p: Vector2<V>) -> V {
    let ix = p[0].floor();
    let iz = p[1].floor();
    let fx = p[0] - ix;
    let fz = p[1] - iz;
    // smoothstep weights so the interpolation is C1 (no creases at cell borders)
    let ux = fx * fx * (vs(3.0) - vs(2.0) * fx);
    let uz = fz * fz * (vs(3.0) - vs(2.0) * fz);
    let cell = |dx: f32, dz: f32| HoskinsHash::hash::<V, DefaultPolicy, 2>(Vector2::new([ix + vs(dx), iz + vs(dz)]));
    let (a, b, c, d) = (cell(0.0, 0.0), cell(1.0, 0.0), cell(0.0, 1.0), cell(1.0, 1.0));
    let ab = (b - a).mul_adde(ux, a); // mix(a, b, ux)
    let cd = (d - c).mul_adde(ux, c); // mix(c, d, ux)
    (cd - ab).mul_adde(uz, ab) // mix(ab, cd, uz)
}

/// 2D value-noise fBM in `~[0, 1)`: `octaves` layers with frequency doubling and
/// amplitude halving (a 1/f spectrum), normalized to keep the output range.
#[inline]
fn fbm2(mut p: Vector2<V>, octaves: u32) -> V {
    let mut sum = V::ZERO;
    let mut amp = V::ONE;
    let mut total = V::ZERO;
    for _ in 0..octaves {
        sum = value_noise(p).mul_adde(amp, sum); // sum += amp * noise
        total = total + amp;
        p = p * V::TWO; // next octave: double frequency
        amp = amp * V::HALF; // ...half amplitude
    }
    sum / total
}

// --- the renderer --------------------------------------------------------------

/// Enhanced sphere tracing (Keinert et al. 2014, "Enhanced Sphere Tracing"),
/// returning the hit distance `t` along `ro + t*rd`, or `None` if the ray escapes.
///
/// Two improvements over the textbook loop:
///
/// 1. **Over-relaxation.** Each step advances by `omega * radius` with `omega` in
///    `[1, 2)` instead of just `radius`, reaching the surface in fewer steps. If
///    two consecutive unbounding spheres fail to overlap (`radius_i + radius_{i-1}
///    < step`) the relaxed step may have tunneled through geometry, so we back up
///    and fall back to plain (`omega = 1`) sphere tracing from there.
///
/// 2. **Iteration-limit is not a miss (prevents poke-through).** Returning `None`
///    the instant the loop hits `MAX_STEPS` conflates "ran out of steps" with
///    "escaped to the sky". A Lipschitz-normalized field (like a displaced
///    surface) only gives a _fraction_ of the true distance per step, so
///    grazing/crevice rays routinely exhaust the budget while still converging,
///    and would get painted as background, leaking sky through the solid. Here,
///    **only a ray that escapes past `MAX_DIST` is background**. A ray that uses up
///    its budget while still in bounds was closing on the surface, so we return its
///    closest-approach point.
///    The screen-space error `radius / t` (the unbounding sphere's projected
///    angular size) is tracked to pick that closest-approach `t` and to terminate
///    early once it drops below `pixel_radius` (sub-pixel = converged).
fn march<S: SDF<V, 3>>(scene: &S, ro: F3, rd: F3, pixel_radius: f32) -> Option<f32> {
    const MAX_STEPS: u32 = 128;
    const MAX_DIST: f32 = 40.0;
    const OMEGA0: f32 = 1.2; // over-relaxation factor in [1, 2)

    // Sign of the field at the origin, so the test works whether we start in- or
    // outside the surface (radius is then |signed distance|).
    let sign = if sc(scene.eval(v3(ro[0], ro[1], ro[2]))) < 0.0 {
        -1.0
    } else {
        1.0
    };

    let mut omega = OMEGA0;
    let mut t = 0.0f32;
    let mut step = 0.0f32;
    let mut prev_radius = 0.0f32;
    let mut candidate_t = 0.0f32;
    let mut candidate_error = f32::INFINITY;

    for _ in 0..MAX_STEPS {
        let p = add(ro, muls(rd, t));
        let signed_radius = sign * sc(scene.eval(v3(p[0], p[1], p[2])));
        let radius = signed_radius.abs();

        // Over-relaxation overshot if consecutive unbounding spheres no longer
        // overlap. Undo the relaxed part of the last step and stop relaxing.
        let sor_fail = omega > 1.0 && (radius + prev_radius) < step;
        if sor_fail {
            step -= omega * step;
            omega = 1.0;
        } else {
            step = signed_radius * omega;
        }
        prev_radius = radius;

        // radius / t is the sphere's projected (screen-space) size. Keep the
        // smallest one seen as the best intersection candidate.
        let error = radius / t;
        if !sor_fail && error < candidate_error {
            candidate_t = t;
            candidate_error = error;
        }
        if (!sor_fail && error < pixel_radius) || t > MAX_DIST {
            break;
        }
        t += step;
    }

    // Background ONLY if the ray escaped to the far plane. Exhausting the
    // iteration budget while still in bounds is not a miss (the ray was
    // converging on the surface), so we return its closest-approach candidate.
    if t > MAX_DIST { None } else { Some(candidate_t) }
}

/// Inigo Quilez's soft shadow: march a ray from `ro` toward the sun and return a
/// visibility factor in `[0, 1]`. Instead of a hard hit/miss test, we track the
/// closest the ray ever passes to the surface relative to how far it has gone
/// (`k * h / t`). A ray that skims an occluder is partially shadowed, which gives
/// smooth penumbrae for free. `k` controls penumbra sharpness (larger = harder).
fn soft_shadow<S: SDF<V, 3>>(scene: &S, ro: F3, rd: F3, k: f32) -> f32 {
    const MAX_STEPS: u32 = 256;
    const MAX_DIST: f32 = 40.0;

    let mut res = 1.0f32;
    let mut t = 0.02; // small offset so we don't immediately hit the origin surface
    for _ in 0..MAX_STEPS {
        let p = add(ro, muls(rd, t));
        let h = sc(scene.eval(v3(p[0], p[1], p[2])));
        if h < 1e-3 {
            return 0.0; // fully occluded
        }
        res = res.min(k * h / t);
        t += h;
        if t > MAX_DIST {
            break;
        }
    }
    res.clamp(0.0, 1.0)
}

/// Shade a terrain hit: a mountain albedo keyed on elevation (the hit's `y`) and
/// steepness (from the normal), lit with Lambertian diffuse, a soft self-shadow,
/// ambient fill, and a faint sky term from above. The unit normal comes from one
/// `normal` call (a central-difference tap, courtesy of [`FiniteDiff`]).
fn shade<S: GradientSdf<V, 3>>(scene: &S, p: F3, light_dir: F3) -> F3 {
    let g = scene.normal(v3(p[0], p[1], p[2]));
    let n = [sc(g[0]), sc(g[1]), sc(g[2])];

    // Color by where on the mountain we are: height = p.y, slope = 1 - n.y.
    let albedo = terrain_albedo(p[1], 1.0 - n[1].max(0.0));

    // Start the shadow ray just off the surface, along the normal, to avoid the
    // marcher re-detecting the surface we are standing on.
    let shadow_origin = add(p, muls(n, 2e-3));
    let shadow = soft_shadow(scene, shadow_origin, light_dir, 12.0);

    let diffuse = dot(n, light_dir).max(0.0) * shadow;
    let ambient = dot(n, [0.0, 1.0, 0.0]).max(0.0) * 0.08;
    let mut col = muls(albedo, ambient + (1.0 - ambient) * diffuse);
    // a cool sky fill from straight up rounds out the shadowed side
    let sky = clamp01(0.5 * (n[1] + 1.0)) * 0.18;
    col = add(col, muls([0.35, 0.45, 0.65], sky));
    col
}

/// Render `scene` to an RGB byte buffer (row-major, top row first). Any
/// `SDF<V, 3>` works: wrapping it in [`FiniteDiff`] supplies the numerical
/// `normal` that `shade` needs, while marching uses the forwarded `eval`.
fn render<S: SDF<V, 3> + Sync>(scene: S, width: usize, height: usize) -> Vec<u8> {
    // Wrap the scene once: FiniteDiff forwards `eval` for marching and supplies a
    // central-difference `normal` for shading.
    let scene = FiniteDiff::with_eps(scene, vs(1e-3));

    // Low pinhole camera looking across the terrain toward the mountains/horizon.
    let ro = [2.6f32, 1.95, 2.9];
    let target = [-0.5f32, 0.25, 0.0];
    let fwd = norm(sub(target, ro));
    let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
    let up = cross(right, fwd);
    let fov = 3f32; // smaller = wider angle (more landscape in frame)

    let light_dir = norm([0.55, 0.42, -0.45]); // low sun for long mountain shadows
    let aspect = width as f32 / height as f32;

    // Projected (angular) half-size of one pixel at unit distance: a step of one
    // pixel in `w` moves the ray's up-component by `(2/height)/fov`, so its radius
    // is half that. Below this, an unbounding sphere is sub-pixel, which makes
    // this the march's screen-space convergence threshold.
    let pixel_radius = 1.0 / (height as f32 * fov);

    let mut buf = vec![0u8; width * height * 3];
    // One Rayon task per image row: rays are independent, the scene is shared by
    // shared reference (`&scene`, hence the `Sync` bound), and each task writes
    // only its own row slice, so no synchronization is needed.
    buf.par_chunks_mut(width * 3).enumerate().for_each(|(py, row)| {
        for px in 0..width {
            // Normalised screen coords in [-1, 1], y up.
            let u = (2.0 * (px as f32 + 0.5) / width as f32 - 1.0) * aspect;
            let w = 1.0 - 2.0 * (py as f32 + 0.5) / height as f32;
            let rd = norm(add(fwd, add(muls(right, u / fov), muls(up, w / fov))));

            let color = match march(&scene, ro, rd, pixel_radius) {
                Some(t) => {
                    let p = add(ro, muls(rd, t));

                    let lit = shade(&scene, p, light_dir);
                    //const PEAK: f32 = 0.8;
                    //let low = 1.0 - smoothstep(0.0, 0.4 * PEAK, p[1]);
                    //let fog = (1.0 - (-0.015 * t).exp()).min(0.25) * low;
                    //mix(lit, [0.72, 0.80, 0.92], fog)

                    lit
                }
                None => {
                    // Sky gradient as a background.
                    let s = 0.5 * (rd[1] + 1.0);
                    add(muls([0.55, 0.70, 0.95], s), muls([0.95, 0.95, 0.95], 1.0 - s))
                }
            };

            let o = px * 3;
            for k in 0..3 {
                // sqrt for a cheap gamma curve, then to 8-bit.
                row[o + k] = (color[k].clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u8;
            }
        }
    });
    buf
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "raymarch.png".to_string());
    let (width, height) = (1920usize * 2, 960usize * 2);

    // The 2D Julia set rendered as mountains: displace the ground plane (y = 0)
    // upward by amp*exp(-falloff*d), where d is the Julia exterior distance estimate
    // at (x, z). d is 0 on/inside the set and grows outside, so the height peaks at
    // amp on the set's fractal filaments (which become mountain ridges) and decays
    // smoothly to a flat plain. (A displaced plane is exactly a heightfield, the
    // constant-normal special case of normal displacement.)
    //
    // `with_bailout` is the key: Julia2D's default bailout (|z|=16) creases the DE at
    // every escape-time contour, which shows up as banding on the slopes. A large
    // bailout shrinks those creases away (the zero-set is unchanged). Plain f32 is
    // fine. dz2 overflows near the set, but d there is ~0 either way, so it never
    // shows. The height field stays SIMD-generic (it runs on whatever V is).
    let julia = Julia2D::<V>::new(Vector2::new([vs(-0.8), vs(0.156)]), 160).with_bailout(vs(1.0e10));
    let amp = vs(0.8); // peak mountain height above the plain
    let falloff = vs(2.5); // how quickly elevation decays away from the set

    // Julia mountains + a gentle 2D value-noise fBM texture (from the library's
    // lattice hash), folded into one heightfield. Two things keep it clean:
    //  - The noise is a function of (x, z) only (a true heightfield), not of the
    //    query y, so the displaced surface is well-defined.
    //  - It is faded out toward the flat plateau (`weight -> 0` as the height nears
    //    the peak). The set's interior is a perfectly flat top. Bumping it makes
    //    grazing rays that skim it catch the bumps and raise its far edge, so the
    //    top stays flat while the plain and slopes get the texture.
    // Folding into the one Displacement also avoids a second 1/(1+K) normalization
    // (which would halve the march step and worsen that grazing), at unchanged cost.
    const FREQ: f32 = 6.0; // noise grain (larger = finer)
    const AMP: f32 = 0.02; // perturbation magnitude (small)
    let scene = Displacement::new(
        Plane3D {
            n: v3(0.0, 1.0, 0.0),
            h: vs(0.0),
        },
        move |p: Vec3| {
            let d = julia.eval(Vector2::new([p[0], p[2]])); // smooth DE: 0 on/inside, >0 outside
            let h = amp * (-falloff * d).exp(); // mountain height in [0, amp]
            let weight = V::ONE; // - h / amp; // 1 on the plain, 0 on the flat peak
            let noise = vs(AMP) * (fbm2(Vector2::new([p[0] * vs(FREQ), p[2] * vs(FREQ)]), 5) - vs(0.5));
            h + noise * weight
        },
        vs(4.0), // Lipschitz bound (covers the mountains ~2 + the gentle noise ~0.5)
    );

    let pixels = render(scene, width, height);

    image::RgbImage::from_raw(width as u32, height as u32, pixels)
        .expect("buffer matches dimensions")
        .save(&path)
        .expect("failed to write image");

    eprintln!("wrote {path} ({width}x{height})");
}
