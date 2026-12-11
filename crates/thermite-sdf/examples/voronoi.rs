//! Renders the `thermite-sdf` Voronoi fields to a 2x2 comparison PNG.
//!
//! Each quadrant samples one field over the same patch of the unit lattice and
//! maps its distance to color (IQ-style isolines, plus highlighted borders for
//! the edge fields):
//!
//! ```text
//!   +-----------------+-----------------+
//!   | F1 (cellular)   | Smooth Voronoi  |
//!   +-----------------+-----------------+
//!   | Edges (exact)   | Edges (cheap)   |
//!   +-----------------+-----------------+
//! ```
//!
//! The exact/cheap edge tiles are the interesting comparison: exact gives uniform
//! line widths and equidistant isolines, the cheap one-pass approximation shows
//! the classic uneven/broken borders.
//!
//! Run with:
//!
//! ```text
//! cargo run -p thermite-sdf --example voronoi --release
//! ```
//!
//! Writes a PNG (`voronoi.png` by default, or the first CLI argument).

use thermite::math::policy::DefaultPolicy;
use thermite::prelude::*;
use thermite_geometry::soa::prim::Vector2;
use thermite_sdf::{HoskinsHash, Quadratic, SDF, SmoothVoronoi, Voronoi, VoronoiEdges};

/// One ray/sample at a time, so a 1-lane scalar vector is the natural element
/// type. The same generic `SDF` code would batch 8 samples on `f32x8`.
type V = thermite::Vector<f32>;

#[inline]
fn vs(x: f32) -> V {
    V::splat(x)
}
#[inline]
fn sc(x: V) -> f32 {
    x.extract::<0>()
}

// --- small scalar color helpers ------------------------------------------------

type F3 = [f32; 3];

#[inline]
fn mix(a: F3, b: F3, t: f32) -> F3 {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}
#[inline]
fn muls(a: F3, s: f32) -> F3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
/// Inigo Quilez's cosine palette: `a + b * cos(2pi*(c*t + d))` per channel.
#[inline]
fn palette(t: f32, a: F3, b: F3, c: F3, d: F3) -> F3 {
    let mut o = [0.0f32; 3];
    for k in 0..3 {
        o[k] = a[k] + b[k] * (std::f32::consts::TAU * (c[k] * t + d[k])).cos();
    }
    o
}

/// Cellular look: a smooth color ramp keyed on the F1 distance, modulated by
/// thin isolines so the conical distance profile of each cell is visible.
#[inline]
fn shade_cellular(d: f32) -> F3 {
    let base = palette(d, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [0.00, 0.33, 0.67]);
    let iso = 0.5 + 0.5 * (64.0 * d).sin();
    muls(base, 0.55 + 0.45 * iso)
}

/// Edge look: dark cells with bright borders (distance -> 0) and faint isolines,
/// after IQ's `exact_distance.glsl` mainImage.
#[inline]
fn shade_edges(d: f32) -> F3 {
    // grayscale isolines that fade in away from the border
    let iso = d * (0.5 + 0.5 * (64.0 * d).sin());
    let mut col = [iso, iso, iso];
    // borders in warm orange
    col = mix([1.0, 0.55, 0.10], col, smoothstep(0.03, 0.06, d));
    col
}

/// Sample `field` over `[0, SPAN]^2` (in lattice units) into an `sz * sz` RGB
/// tile, coloring each pixel with `shade`.
fn render_tile<S, Shade>(field: &S, sz: usize, shade: Shade) -> Vec<F3>
where
    S: SDF<V, 2>,
    Shade: Fn(f32) -> F3,
{
    // How many lattice cells span the tile. A non-integer offset keeps the view
    // off the lattice's axes of symmetry.
    const SPAN: f32 = 6.0;
    const OFF: f32 = 0.37;

    let mut out = vec![[0.0f32; 3]; sz * sz];
    for py in 0..sz {
        for px in 0..sz {
            let x = OFF + SPAN * (px as f32 + 0.5) / sz as f32;
            let y = OFF + SPAN * (py as f32 + 0.5) / sz as f32;
            let d = sc(field.eval(Vector2::new([vs(x), vs(y)])));
            out[py * sz + px] = shade(d);
        }
    }
    out
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "voronoi.png".to_string());
    let tile = 512usize; // per-quadrant size; full image is 2*tile square
    let gap = 4usize; // separator between quadrants
    let full = 2 * tile + gap;

    // The four fields, all on the default unit lattice + SinHash.
    let f1 = Voronoi::<V>::new();
    let smooth = SmoothVoronoi::<V, DefaultPolicy, Quadratic, HoskinsHash>::new(vs(0.08));
    let exact = VoronoiEdges::<V, DefaultPolicy, true, HoskinsHash>::new();
    let cheap = VoronoiEdges::<V, DefaultPolicy, false, HoskinsHash>::new();

    eprintln!("rendering F1...");
    let t_f1 = render_tile(&f1, tile, shade_cellular);
    eprintln!("rendering smooth...");
    let t_sm = render_tile(&smooth, tile, shade_cellular);
    eprintln!("rendering exact edges...");
    let t_ex = render_tile(&exact, tile, shade_edges);
    eprintln!("rendering cheap edges...");
    let t_ch = render_tile(&cheap, tile, shade_edges);

    // Compose into one image. Quadrant order: TL=F1, TR=smooth, BL=exact, BR=cheap.
    let mut buf = vec![32u8; full * full * 3]; // gap pixels are dark gray
    let mut blit = |tile_px: &[F3], ox: usize, oy: usize| {
        for py in 0..tile {
            for px in 0..tile {
                let c = tile_px[py * tile + px];
                let o = ((oy + py) * full + (ox + px)) * 3;
                for k in 0..3 {
                    // sqrt for a cheap gamma curve, then to 8-bit
                    buf[o + k] = (c[k].clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u8;
                }
            }
        }
    };
    blit(&t_f1, 0, 0);
    blit(&t_sm, tile + gap, 0);
    blit(&t_ex, 0, tile + gap);
    blit(&t_ch, tile + gap, tile + gap);

    image::RgbImage::from_raw(full as u32, full as u32, buf)
        .expect("buffer matches dimensions")
        .save(&path)
        .expect("failed to write image");

    eprintln!("wrote {path} ({full}x{full})");
}
