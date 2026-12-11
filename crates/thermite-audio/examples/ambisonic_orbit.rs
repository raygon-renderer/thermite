//! Ambisonics proof of concept: two moving sources encoded to a 3rd-order AmbiX bus.
//!
//! ```text
//! cargo run -p thermite-audio --example ambisonic_orbit --release
//! cargo run -p thermite-audio --example ambisonic_orbit --release -- path/to/out_dir
//! ```
//!
//! Writes two files (default directory `renders/`):
//!
//! - `ambisonic_orbit_ambix.wav`: 16 channels, ACN / SN3D. Play it through any AmbiX
//!   binaural decoder (for example the IEM BinauralDecoder plugin in a DAW) for the full
//!   3D image, elevation included.
//! - `ambisonic_orbit_stereo.wav`: a quick listen, decoded with two virtual cardioids
//!   pointing left and right. Left/right only, front/back and height collapse.
//!
//! The scene, 16 seconds:
//!
//! - Noise bursts circling the head once every 8 seconds at ear height, starting in
//!   front and turning toward the left.
//! - Tone pips held on the left, climbing from 45 degrees below to 75 degrees above.
//!
//! Each block, both sources' directions are encoded in one call at the native vector
//! width (one lane each) into packed weight rows, `encode_block` mixes the `[T][G]`
//! source samples into the `[T][16]` bus with `f32x16` frames, and `decode_block`
//! produces stereo in lanes 0 and 1 of each output frame.

use std::f32::consts::TAU;
use std::path::{Path, PathBuf};

use thermite::prelude::*;
use thermite_audio::spatial::ambisonics::{Decoder, Encoder, decode_block, encode_block, virtual_mic};
use thermite_special::RealSpecialMath;

const RATE: u32 = 48_000;
const SECONDS: f32 = 16.0;
const BLOCK: usize = 128;
const L: usize = 3;
const N: usize = (L + 1) * (L + 1);
const SOURCES: usize = 2;

/// xorshift64 white noise in [-1, 1). thermite-rng has no generator yet.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// Unit vector from azimuth (counterclockwise from front) and elevation, in radians.
fn direction(azimuth: f32, elevation: f32) -> [f32; 3] {
    let (sa, ca) = azimuth.sin_cos();
    let (se, ce) = elevation.sin_cos();
    [ca * ce, sa * ce, se]
}

fn main() -> Result<(), hound::Error> {
    let dir = std::env::args()
        .nth(1)
        .map_or_else(|| PathBuf::from("renders"), PathBuf::from);
    std::fs::create_dir_all(&dir)?;

    let out_dir: &Path = &dir;
    thermite::dispatch_dyn!(for<S> |out_dir: &Path| -> Result<(), hound::Error> { render::<f32xN, f32x16>(out_dir) })
}

/// `V` is the voice-width vector (directions, one per lane), `F` the 16-lane frame.
#[thermite::dispatch(F)]
fn render<V, F>(out_dir: &Path) -> Result<(), hound::Error>
where
    V: FloatVector<Element = f32> + RealSpecialMath,
    F: FloatVector<Element = f32>,
{
    let spec = |channels| hound::WavSpec {
        channels,
        sample_rate: RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let ambix_path = out_dir.join("ambisonic_orbit_ambix.wav");
    let stereo_path = out_dir.join("ambisonic_orbit_stereo.wav");
    let mut ambix = hound::WavWriter::create(&ambix_path, spec(N as u16))?;
    let mut stereo = hound::WavWriter::create(&stereo_path, spec(2))?;

    let enc = Encoder::<V, L, N>::new();
    let left = virtual_mic::<F>([0.0, 1.0, 0.0], 0.5);
    let right = virtual_mic::<F>([0.0, -1.0, 0.0], 0.5);
    let dec = Decoder::<F, N>::from_rows(&[left, right]);

    let mut noise = Noise(0x2545_F491_4F6C_DD1D);
    let mut pip_phase = 0.0f32;

    let mut src = vec![0.0f32; BLOCK * SOURCES];
    let mut weights = [0.0f32; SOURCES * N];
    let mut bus = vec![0.0f32; BLOCK * N];
    let mut out = vec![0.0f32; BLOCK * N];

    let total = (SECONDS * RATE as f32) as usize;
    let dt = 1.0 / RATE as f32;
    let mut n0 = 0;
    while n0 < total {
        let len = BLOCK.min(total - n0);
        let src = &mut src[..len * SOURCES];
        let bus = &mut bus[..len * N];
        let out = &mut out[..len * N];

        // Source samples for this block, [T][G]: both voices' samples side by side.
        for i in 0..len {
            let t = (n0 + i) as f32 * dt;
            // Bursts: 6 per second, each a 40 ms exponential decay.
            let burst = (-(t * 6.0).fract() / 6.0 / 0.04).exp();
            src[i * SOURCES] = 0.3 * burst * noise.next();
            // Pips: 3 per second, 80 ms long, 1.5 kHz.
            let gate = if (t * 3.0).fract() < 0.24 { 1.0 } else { 0.0 };
            pip_phase = (pip_phase + 1500.0 * dt).fract();
            src[i * SOURCES + 1] = 0.2 * gate * (TAU * pip_phase).sin();
        }

        // Directions at the block center: constant per block, which at 128 samples moves
        // the orbiting source by about a third of a degree. One lane per source. The
        // unused lanes stay +x, a valid unit vector whose rows are not written.
        let t = (n0 + len / 2) as f32 * dt;
        let dirs = [
            direction(TAU * t / 8.0, 0.0),
            direction(TAU / 4.0, (-45.0 + 120.0 * t / SECONDS).to_radians()),
        ];
        let mut xyz = [[0.0f32; 16]; 3];
        xyz[0] = [1.0; 16];
        for (g, d) in dirs.iter().enumerate() {
            for i in 0..3 {
                xyz[i][g] = d[i];
            }
        }
        enc.encode(
            V::from_slice(&xyz[0]),
            V::from_slice(&xyz[1]),
            V::from_slice(&xyz[2]),
            &mut weights,
        );

        bus.fill(0.0);
        out.fill(0.0);
        encode_block::<F>(&weights, src, bus);
        decode_block::<F, N>(&dec, bus, out);

        for i in 0..len {
            for c in 0..N {
                ambix.write_sample(bus[i * N + c])?;
            }
            stereo.write_sample(out[i * N])?;
            stereo.write_sample(out[i * N + 1])?;
        }
        n0 += len;
    }

    ambix.finalize()?;
    stereo.finalize()?;
    println!("wrote {}", ambix_path.display());
    println!("wrote {}", stereo_path.display());
    Ok(())
}
