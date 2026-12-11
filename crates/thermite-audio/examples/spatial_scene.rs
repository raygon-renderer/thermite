//! A whole spatial scene rendered offline through the complete chain: twelve sources
//! from half a metre to 750 m, a few near ones on the direct HRTF path and the rest on a
//! 3rd-order ambisonic bus, all with propagation delay (time of flight and Doppler), air
//! absorption, distance gain and a reverb send into a 16-line FDN, heard by a listener
//! who slowly turns their head.
//!
//! ```text
//! cargo run -p thermite-audio --example spatial_scene --release --features realfft
//! cargo run -p thermite-audio --example spatial_scene --release --features realfft -- renders/scene.wav dur:30 temp:5 rh:80 seed:7
//! ```
//!
//! Arguments: the output (default `renders/spatial_scene.wav`), then `dur:SECONDS` (how
//! long the sources play, default 20, plus a 3 s tail in the file), `temp:C` and `rh:PERCENT`
//! (air temperature and humidity: the speed of sound and the air absorption, default 20 C
//! and 50 %), `seed:N` (the noise sources), `hz:N` (physics updates per second, default 60)
//! and `motion:MODE` (`mixed`, the default, gives each source its own mode, `interpolate`,
//! `extrapolate` or `hold` apply to every source, and `stair` makes each block ramps to the newest
//! update, the unsmoothed staircase, for A/B listening), `wet:DB` (reverb send relative to
//! the room's physical critical-distance level, default -12, 0 = physical), `rt:SECONDS`
//! (decay, default 1) and `volume:M3` (room volume, default 4000), `scene:siren` (only a
//! siren driving past from right to left: `speed:M_S`, default 25, `offset:M`, the road's
//! distance in front, default 10, and sample `renders/siren.wav`, default 24 s) and
//! `sample:PATH` (the played sample), `bilateral` (below), `lanedec` (decode the
//! head-centred bus with the full filter matrix in `LaneUpols`, bus channels in lanes,
//! instead of mid/side, needs feature `thermite-fft`, which also moves the bilateral
//! decode to `LaneUpols`). Needs `renders/knock_trim.wav`
//! (any mono or stereo WAV works). Prints each source's motion mode and the time per stage
//! against the audio's length.
//!
//! `bilateral` renders the bus voices through a bilateral ambisonic bus instead: one
//! 16-channel bus per ear, each voice encoded at its direction from that ear and delayed
//! by its distance from that ear, decoded by bilateral MagLS filters (each ear's filters
//! read only its own bus). The interaural time difference then comes from the
//! propagation delays rather than from the order-3 decode, which suits many bus voices
//! close enough for the ears' paths to differ (rain on and around a listener). Voices are
//! encoded in the head frame, so head rotation is carried by re-encoding every block and
//! the bus needs no rotation. Cost: two delays, two air filters and two encodes per bus
//! voice, and a 32-channel decode. Direct voices are unchanged.
//!
//! The pattern, per 128-frame block (lanes = voices everywhere before the bus):
//!
//! 1. **Control** (block rate, scalar per source then vectors per voice group): spawn
//!    voices into free lanes ([`VoicePool`], where a new lane's delay history is cleared and
//!    its delay snapped to the time of flight), push the physics updates due (positions
//!    and velocities at `hz`, as a game's bridge would) into each group's [`Smoother`],
//!    smoothed positions at the block's end, distance `r`, the propagation delay target
//!    `r fs / c` with the motion's ramp and teleports ([`Propagation::set_target_with`]), the air
//!    filter's coefficients ([`AirTable::coefs_p`]), the distance gain ([`DistanceLaw`]),
//!    the reverb send ([`ReverbSend`]). Bus voices fold gain and spread ([`cap_gains`])
//!    into their encoder weights ([`Encoder::encode_scaled`], and inside [`INSIDE`] the
//!    spread widens toward the whole sphere, [`inside_cap`]), direct voices look up
//!    their head-relative HRTF ([`DirectGrid::lookup`]) and their per-ear near-field
//!    shelves ([`NearField::shelves`]: rigid-sphere head model, identity beyond the
//!    HRIR set's 1.2 m, so the 1.5 m orbit is unchanged and the bee at 0.6 m and the
//!    shaker at 0.9 m gain level difference between the ears).
//! 2. **Synthesis**: noise and oscillator nodes, one voice per lane, then each voice is
//!    staged into its class's rows `[T][LANES]` (knocks read from the sample).
//! 3. **Voices**: per group, [`Propagation`] then [`AirFilter`] in place
//!    ([`process_block`]), then the ramped direct gain and the ramped reverb send, summed
//!    over voices into one mono send.
//! 4. **Encode**: bus voices into the world-frame bus ([`encode_block_ramped`]).
//! 5. **Reverb**: the send through the FDN, one line per bus channel at SN3D diffuse
//!    gains ([`apply_sn3d_diffuse`]), added to the bus. Direct voices send here too.
//! 6. **Rotate**: the bus into the head frame ([`Rotator`]).
//! 7. **Decode**: MagLS binaural filters from the embedded SADIE II D1 set (mid/side
//!    when the design is left-right symmetric).
//! 8. **Direct**: the direct voices through [`DirectBank`] (per-voice HRIRs and per-ear
//!    delays), added to the decoded bus.
//!
//! All vector code runs inside one `dispatch_dyn!` (the best SIMD backend for this
//! CPU): the engine is built there and each block is a `#[thermite::dispatch]` call.

use std::path::PathBuf;
use std::time::Instant;

use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;
use thermite_dsp::conv::{MimoUpols, RealFft};
#[cfg(feature = "thermite-fft")]
use thermite_dsp::conv::LaneUpols;
use thermite_dsp::filter::{FirstOrder, Pinkpass};
use thermite_dsp::node::{BlockSliceNode, Owned, process_block};
use thermite_dsp::noise::{Noise, brown, pink};
use thermite_audio::oscillator::PolySaw;
use thermite_dsp::oscillator::Sine;
use thermite_audio::policy::DefaultAudioPolicy;
use thermite_audio::pool::{Slot, VoicePool};
use thermite_dsp::resample::resample;
use thermite_audio::reverb::fdn::{Fdn, FdnParams, OwnedFdn};
use thermite_audio::reverb::ir::apply_sn3d_diffuse;
use thermite_audio::spatial::ambisonics::{Encoder, encode_block_ramped};
use thermite_audio::spatial::binaural::{
    Bilateral, DecoderFilters, HrirSet, MagLs, MidSideDecoder, ear_paths, magls, set_filters, symmetry_error,
};
use thermite_audio::spatial::direct::{Crossfade, DirectBank, DirectGrid, DirectHrtf};
use thermite_audio::spatial::distance::{
    AirFilter, AirTable, DistanceLaw, ReverbSend, cap_gains, critical_distance, delay_samples, inside_cap,
    speed_of_sound,
};
use thermite_audio::spatial::motion::{MotionBlock, MotionConfig, MotionMode, Smoother, Snapshot};
use thermite_audio::spatial::near::NearField;
use thermite_audio::spatial::propagation::{DopplerScale, Propagation};
use thermite_audio::spatial::rotation::{Rotator, ShRotation, head_rotation};
use thermite_special::RealSpecialMath;

const RATE: f64 = 48_000.0;
const BLOCK: usize = 128;
const L: usize = 3;
const N: usize = (L + 1) * (L + 1);
/// Bus decoder filter taps.
const FILTER: usize = 512;
/// Direct-path HRIR taps.
const DIRECT_TAPS: usize = 64;
/// Seconds rendered after the sources stop (reverb tail, time of flight).
const TAIL: f64 = 3.0;
/// Doppler slope limit and teleport threshold (samples): see [`Propagation`].
const MAX_SLEW: f32 = 0.5;
const TELEPORT: f32 = 256.0;
/// Default closest distance (m, `min_r:`), so a source passing through the head stays
/// finite. It also bounds the near-field model's strongest low-frequency ILD.
const MIN_R: f64 = 0.1;
/// Bus voices closer than this (m) spread toward the whole sphere ([`inside_cap`]).
const INSIDE: f32 = 0.15;
/// Spherical-head radius (m) of the near-field model (Spagnol et al.'s 8.75 cm) and the
/// HRIR set's measurement distance (SADIE II: 1.2 m).
const HEAD_RADIUS: f64 = 0.0875;
const SADIE_DISTANCE: f64 = 1.2;
/// Burst edge ramps, samples (5 ms).
const EDGE: usize = 240;
/// Reverb defaults: mid-band decay (s) and room volume (m^3), which set the critical
/// distance, and the send's offset from that physical level (dB). A closed room's
/// critical distance (about 3.6 m here) puts every far source mostly in the reverb. The
/// scene is mostly outdoors, so the default sits well below it.
const RT: f32 = 1.0;
const VOLUME: f64 = 4000.0;
const WET_DB: f32 = -12.0;

/// Timed stages, in render order.
const STAGES: [&str; 8] = [
    "control",
    "synthesis",
    "voices",
    "encode",
    "reverb",
    "rotate",
    "decode",
    "direct",
];

/// A source's path in the world frame (x front, y left, z up, metres, seconds).
#[derive(Debug, Clone, Copy)]
enum Motion {
    Fixed([f64; 3]),
    /// A horizontal circle at `height`, counterclockwise from azimuth `phase` (rad).
    Orbit {
        radius: f64,
        height: f64,
        period: f64,
        phase: f64,
    },
    /// Constant velocity from `start`.
    Line {
        start: [f64; 3],
        velocity: [f64; 3],
    },
    /// Along unit `dir`, distance `r0 + amp sin(2 pi t / period)`.
    Radial {
        dir: [f64; 3],
        r0: f64,
        amp: f64,
        period: f64,
    },
    /// Jumps between `a` and `b` every `every` seconds (teleports).
    Hop {
        a: [f64; 3],
        b: [f64; 3],
        every: f64,
    },
}

impl Motion {
    /// The velocity (m/s) a physics engine would report: a central difference of the path
    /// over 1 ms, or `None` for paths that jump.
    fn velocity(&self, t: f64) -> Option<[f64; 3]> {
        if matches!(self, Motion::Hop { .. }) {
            return None;
        }
        let h = 5e-4;
        let (a, b) = (self.at(t - h), self.at(t + h));
        Some([0, 1, 2].map(|i| (b[i] - a[i]) / (2.0 * h)))
    }

    fn at(&self, t: f64) -> [f64; 3] {
        use std::f64::consts::TAU;
        match *self {
            Motion::Fixed(p) => p,
            Motion::Orbit {
                radius,
                height,
                period,
                phase,
            } => {
                let a = phase + TAU * t / period;
                [radius * a.cos(), radius * a.sin(), height]
            }
            Motion::Line { start, velocity } => [0, 1, 2].map(|i| start[i] + velocity[i] * t),
            Motion::Radial { dir, r0, amp, period } => {
                let r = r0 + amp * (TAU * t / period).sin();
                dir.map(|d| d * r)
            }
            Motion::Hop { a, b, every } => {
                if ((t / every) as usize).is_multiple_of(2) {
                    a
                } else {
                    b
                }
            }
        }
    }
}

/// What a source plays. Oscillators and noises run as synthesis nodes, one lane each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Knock,
    Pink,
    Brown,
    Saw,
    Sine,
}

/// The synthesized kinds, in [`Synth`] order.
const SYNTH_KINDS: [Kind; 4] = [Kind::Pink, Kind::Brown, Kind::Saw, Kind::Sine];

#[derive(Debug, Clone, Copy)]
struct Source {
    name: &'static str,
    kind: Kind,
    /// Oscillator frequency (Hz): sweeps exponentially from `.0` to `.1` over `.2`
    /// seconds, repeating (from the burst offset).
    pitch: (f64, f64, f64),
    /// Bursts: every `.0` seconds from `.1`, each `.2` seconds long (knocks play whole).
    /// `None` plays continuously.
    every: Option<(f64, f64, f64)>,
    motion: Motion,
    /// How the physics-rate positions become per-block positions.
    mode: MotionMode,
    /// Direct HRTF path (few, near, important) or the ambisonic bus.
    direct: bool,
    /// Half-angle (degrees) of the spherical cap the source is spread over (bus only).
    spread: f64,
    /// Gain at 1 m.
    level: f64,
    /// Spawn time (s).
    start: f64,
}

/// The scene: sources from half a metre (a bee) to 750 m (an aircraft). Motion modes: fast
/// movers on known paths extrapolate (no latency), orbits and swings interpolate (smooth,
/// one physics interval late), static and teleporting sources hold.
fn scene() -> Vec<Source> {
    use MotionMode::{Extrapolate, Hold, Interpolate};
    let at = |m: Motion| Source {
        name: "",
        kind: Kind::Knock,
        pitch: (0.0, 0.0, 1.0),
        every: None,
        motion: m,
        mode: Interpolate,
        direct: false,
        spread: 0.0,
        level: 1.0,
        start: 0.0,
    };
    let unit = |v: [f64; 3]| {
        let n = norm(v);
        v.map(|x| x / n)
    };
    vec![
        // Direct path: near and exact-ITD.
        Source {
            name: "knock orbiting at 1.5 m",
            every: Some((1.5, 0.0, 0.0)),
            direct: true,
            ..at(Motion::Orbit {
                radius: 1.5,
                height: 0.0,
                period: 12.0,
                phase: 0.0,
            })
        },
        Source {
            name: "bee circling at 0.6 m",
            kind: Kind::Saw,
            pitch: (215.0, 240.0, 0.37),
            direct: true,
            level: 0.03,
            ..at(Motion::Orbit {
                radius: 0.6,
                height: 0.3,
                period: 3.1,
                phase: 3.0,
            })
        },
        Source {
            name: "shaker bursts at 0.9 m",
            kind: Kind::Pink,
            every: Some((0.9, 0.3, 0.08)),
            direct: true,
            level: 0.3,
            mode: Hold,
            ..at(Motion::Fixed([0.7, -0.5, -0.2]))
        },
        // Bus.
        Source {
            name: "stream at 8 m, 35 deg wide",
            kind: Kind::Pink,
            spread: 35.0,
            level: 0.4,
            mode: Hold,
            ..at(Motion::Fixed([6.0, 5.0, -1.5]))
        },
        Source {
            name: "knock at 25 m",
            every: Some((2.0, 0.4, 0.0)),
            level: 8.0,
            mode: Hold,
            ..at(Motion::Fixed([-15.0, -20.0, 0.0]))
        },
        Source {
            name: "knock at 80 m",
            every: Some((3.0, 1.1, 0.0)),
            level: 20.0,
            mode: Hold,
            ..at(Motion::Fixed([60.0, 50.0, 15.0]))
        },
        Source {
            name: "car passing at 12 m, 20 m/s",
            kind: Kind::Saw,
            pitch: (55.0, 55.0, 1.0),
            level: 1.5,
            mode: Extrapolate,
            ..at(Motion::Line {
                start: [-150.0, -12.0, -1.2],
                velocity: [20.0, 0.0, 0.0],
            })
        },
        Source {
            name: "aircraft at 250 m altitude, 70 m/s",
            kind: Kind::Brown,
            level: 150.0,
            mode: Extrapolate,
            ..at(Motion::Line {
                start: [150.0, -700.0, 250.0],
                velocity: [0.0, 70.0, 0.0],
            })
        },
        Source {
            name: "tone swinging 4-16 m",
            kind: Kind::Sine,
            pitch: (440.0, 440.0, 1.0),
            every: Some((8.0, 0.5, 6.0)),
            level: 1.0,
            ..at(Motion::Radial {
                dir: unit([0.3, 1.0, 0.1]),
                r0: 10.0,
                amp: 6.0,
                period: 4.0,
            })
        },
        Source {
            name: "rumble at 235 m (spawns at 2 s)",
            kind: Kind::Brown,
            every: Some((5.0, 2.0, 0.9)),
            level: 150.0,
            start: 2.0,
            mode: Hold,
            ..at(Motion::Fixed([-200.0, 120.0, 30.0]))
        },
        Source {
            name: "chirps orbiting at 40 m",
            kind: Kind::Sine,
            pitch: (300.0, 1200.0, 2.5),
            every: Some((5.0, 1.0, 2.5)),
            level: 4.0,
            ..at(Motion::Orbit {
                radius: 40.0,
                height: 5.0,
                period: 30.0,
                phase: 1.0,
            })
        },
        Source {
            name: "knock teleporting 5 m <-> 23 m",
            every: Some((1.0, 0.25, 0.0)),
            level: 3.0,
            mode: Hold,
            ..at(Motion::Hop {
                a: [3.0, 4.0, 0.0],
                b: [-20.0, -12.0, 2.0],
                every: 4.0,
            })
        },
    ]
}

/// One source for listening to Doppler alone: the sample (a siren) on a straight road
/// `offset` m in front of the listener, driving from right to left at `speed` m/s and
/// passing straight ahead half way through `dur`. Extrapolated, as a game would feed a
/// vehicle with its velocity.
fn siren_scene(dur: f64, speed: f64, offset: f64) -> Vec<Source> {
    let half = 0.5 * speed * dur;
    vec![Source {
        name: "siren driving right to left",
        kind: Kind::Knock,
        pitch: (0.0, 0.0, 1.0),
        every: None,
        motion: Motion::Line {
            start: [offset, -half, 0.0],
            velocity: [0.0, speed, 0.0],
        },
        mode: MotionMode::Extrapolate,
        direct: false,
        spread: 0.0,
        level: 1.0,
        start: 0.0,
    }]
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// The listener's head: yaw +-30 degrees over 14 s, pitch +-8 degrees over 9 s.
fn head(t: f64) -> [[f64; 3]; 3] {
    use std::f64::consts::TAU;
    head_rotation(
        30f64.to_radians() * (TAU * t / 14.0).sin(),
        8f64.to_radians() * (TAU * t / 9.0).sin(),
        0.0,
    )
}

/// Everything the render needs, independent of the SIMD backend.
struct Config {
    sources: Vec<Source>,
    knock: Vec<f32>,
    /// Samples the sources play.
    play: usize,
    /// Samples rendered.
    total: usize,
    speed: f64,
    seed: u64,
    /// Reverb decay (s), room volume (m^3) and send offset (dB).
    rt: f32,
    volume: f64,
    wet_db: f32,
    /// Doppler exaggeration (scale 1 = physical).
    doppler: DopplerScale<f32>,
    /// Closest distance (m) any source is rendered at.
    min_r: f64,
    /// How direct voices crossfade filter changes (`xfade:sample|tile`).
    crossfade: Crossfade,
    /// MagLS `[ear][channel][tap]`, and whether mid/side applies.
    filters: Vec<f32>,
    symmetric: bool,
    grid: DirectGrid,
    /// Near-field shelves for the direct voices (SADIE II measured at 1.2 m).
    near: NearField,
    air: AirTable<3>,
    /// Physics updates per second, and the smoother settings at that rate.
    hz: f64,
    motion: MotionConfig<f32>,
    /// Every voice in this mode instead of its own.
    force: Option<MotionMode>,
    /// Bilateral MagLS filters: the bus voices render through one bus per ear.
    bilateral: Option<DecoderFilters<f32>>,
    /// Decode with `LaneUpols` (inputs in lanes): always for bilateral filters when built
    /// with feature `thermite-fft`, and for the head-centred full matrix with `lanedec`.
    #[cfg_attr(not(feature = "thermite-fft"), allow(dead_code))]
    lanedec: bool,
}

/// The vector bounds `LaneUpols` needs, when it is built.
#[cfg(feature = "thermite-fft")]
trait LaneVec: thermite_complex::RealFloatVector {}
#[cfg(feature = "thermite-fft")]
impl<T: thermite_complex::RealFloatVector> LaneVec for T {}
#[cfg(not(feature = "thermite-fft"))]
trait LaneVec {}
#[cfg(not(feature = "thermite-fft"))]
impl<T> LaneVec for T {}

/// Physics tick `k`'s time in samples.
fn tick_at(k: usize, hz: f64) -> i64 {
    (k as f64 * RATE / hz).round() as i64
}

/// What the render returns.
struct Rendered {
    stereo: Vec<f32>,
    times: [f64; STAGES.len()],
    lanes: usize,
    groups: [usize; 2],
}

/// One voice group's chain: propagation delay, then air absorption.
type Chain<V> = (Owned<V, Propagation<V>>, AirFilter<V, 3>);

/// Voices of one path (direct or bus), `LANES` per group.
struct Voices<V: FloatVectorWithBits> {
    chains: Vec<Chain<V>>,
    /// Per group, `[T][LANES]`.
    rows: Vec<Vec<f32>>,
    /// Bilateral only: the right ear's chains and rows (the fields above are the left's).
    chains_r: Vec<Chain<V>>,
    rows_r: Vec<Vec<f32>>,
    /// Bilateral only: head-frame positions (m) per lane, now and at the motion's target.
    pos: [Vec<f32>; 3],
    pos_t: [Vec<f32>; 3],
    /// Gain and send per group at the last block's end and this block's end.
    gain: Vec<[V; 2]>,
    send: Vec<[V; 2]>,
    pool: VoicePool,
    /// Per group: the motion smoother and this block's motion.
    motion: Vec<Smoother<V>>,
    blocks: Vec<MotionBlock<V>>,
    /// Block-rate control per lane: distance, distance at the motion's target (the delay
    /// ramps to it), world and head directions, spread cosine, level (0 on free lanes).
    r: Vec<f32>,
    rt: Vec<f32>,
    world: [Vec<f32>; 3],
    head: [Vec<f32>; 3],
    cap: Vec<f32>,
    level: Vec<f32>,
}

impl<V: FloatVectorWithBits<Element = f32>> Voices<V>
where
    <V::Bits as GenericVector>::Element: num_traits::NumCast,
    V::Bits: VectorIndices<V>,
{
    #[inline(always)]
    fn new(count: usize, max_delay: usize, motion: MotionConfig<f32>, bilateral: bool) -> Self {
        let l = V::LANES;
        let groups = count.div_ceil(l).max(1);
        let lanes = groups * l;
        let chain = |_| {
            (
                Owned::new(Propagation::new(max_delay, MAX_SLEW, TELEPORT)),
                AirFilter::default(),
            )
        };
        let (bg, bl) = if bilateral { (groups, lanes) } else { (0, 0) };
        Self {
            chains: (0..groups).map(chain).collect(),
            rows: vec![vec![0.0; BLOCK * l]; groups],
            chains_r: (0..bg).map(chain).collect(),
            rows_r: vec![vec![0.0; BLOCK * l]; bg],
            pos: [vec![1.0; bl], vec![0.0; bl], vec![0.0; bl]],
            pos_t: [vec![1.0; bl], vec![0.0; bl], vec![0.0; bl]],
            gain: vec![[V::ZERO; 2]; groups],
            send: vec![[V::ZERO; 2]; groups],
            pool: VoicePool::new(groups, l),
            motion: vec![Smoother::new(motion, MotionMode::Interpolate); groups],
            blocks: Vec::with_capacity(groups),
            r: vec![1.0; lanes],
            rt: vec![1.0; lanes],
            world: [vec![1.0; lanes], vec![0.0; lanes], vec![0.0; lanes]],
            head: [vec![1.0; lanes], vec![0.0; lanes], vec![0.0; lanes]],
            cap: vec![1.0; lanes],
            level: vec![0.0; lanes],
        }
    }

    /// Frees every lane's control (silent until filled again this block).
    #[inline(always)]
    fn clear_control(&mut self) {
        self.level.fill(0.0);
        self.r.fill(1.0);
        self.rt.fill(1.0);
    }
}

/// Synthesis nodes per kind, lanes = voices of that kind, rows `[T][groups * LANES]`.
struct Synth<V: FloatVectorWithBits> {
    pink: Vec<(Noise<V>, Pinkpass<V>)>,
    brown: Vec<(Noise<V>, FirstOrder<V>)>,
    saw: Vec<PolySaw<V>>,
    sine: Vec<Sine<V>>,
    /// Per kind in [`SYNTH_KINDS`] order.
    rows: [Vec<f32>; 4],
    /// Oscillator frequency per lane this block (saw, sine).
    freq: [Vec<f32>; 2],
}

enum BusDecoder<V: FloatVector<Element = f32>> {
    MidSide(Box<MidSideDecoder<V, RealFft<f32>>>),
    Full(Box<MimoUpols<V, RealFft<f32>>>),
    #[cfg(feature = "thermite-fft")]
    Lanes(Box<LaneUpols<V>>),
}

/// `V`: voices (native width). `F`: bus frames (16 lanes). `R`: FDN lines (8 lanes, two
/// vectors = 16 lines).
struct Engine<'a, V, F, R>
where
    V: FloatVectorWithBits<Element = f32> + RealSpecialMath + LaneVec,
    F: FloatVector<Element = f32>,
    R: FloatVectorWithBits<Element = f32>,
{
    cfg: &'a Config,
    /// Per source: its lane once spawned, and its index among its synth kind.
    slots: Vec<Option<Slot>>,
    kind_index: Vec<usize>,
    /// Per source: burst period, offset and length in samples.
    bursts: Vec<Option<[usize; 3]>>,
    /// The next physics tick.
    tick: usize,
    law: DistanceLaw<f32>,
    send_law: ReverbSend<f32>,
    synth: Synth<V>,
    /// Direct and bus voices.
    voices: [Voices<V>; 2],
    enc: Encoder<V, L, N>,
    /// Bus weights `[G][N]`, from the last block's end and this block's.
    w_from: Vec<f32>,
    w_to: Vec<f32>,
    w_scratch: Vec<f32>,
    /// Bilateral only: the right ear's weights and bus, and both buses interleaved
    /// `[T][2N]` (left channels first).
    bilateral: bool,
    w_from_r: Vec<f32>,
    w_to_r: Vec<f32>,
    bus_r: Vec<f32>,
    bus2: Vec<f32>,
    banks: Vec<(DirectBank<V>, Vec<f32>)>,
    /// Per bank, frames since it last held a live voice, and the frames its delay and
    /// filter memory need to ring out: an idle bank past that is skipped.
    bank_idle: Vec<usize>,
    bank_tail: usize,
    hrir: [Vec<f32>; 2],
    fdn: OwnedFdn<R, 2>,
    reverb_gain: f32,
    send: Vec<f32>,
    lines: Vec<f32>,
    bus: Vec<f32>,
    rbus: Vec<f32>,
    table: ShRotation<f32, L, N>,
    rot: Rotator<F, N>,
    dec: BusDecoder<V>,
    dec_buf: Vec<f32>,
    block_out: Vec<f32>,
    out: Vec<f32>,
    times: [f64; STAGES.len()],
}

impl<'a, V, F, R> Engine<'a, V, F, R>
where
    V: FloatVectorWithBits<Element = f32> + RealSpecialMath + TranscendentalMath + TranscendentalMathWithPolicy + LaneVec,
    <V::Bits as GenericVector>::Element: num_traits::NumCast,
    V::Bits: VectorIndices<V>,
    F: FloatVector<Element = f32>,
    R: FloatVectorWithBits<Element = f32> + TranscendentalMath,
    <R::Bits as GenericVector>::Element: num_traits::NumCast,
    <R::Unsigned as GenericVector>::Element: num_traits::NumCast,
    R::Bits: VectorIndices<R>,
{
    /// Called inside `dispatch_dyn!`, so it inlines into the backend's features.
    #[inline(always)]
    fn new(cfg: &'a Config) -> Self {
        assert_eq!(F::LANES, N, "bus frames are one 16-channel frame");
        let l = V::LANES;
        let sources = &cfg.sources;

        // Longest delay per path over the whole scene (block-rate positions).
        let mut max_r = [0.0f64; 2];
        for s in sources {
            let class = usize::from(!s.direct);
            for b in 0..=cfg.total / BLOCK {
                max_r[class] = max_r[class].max(norm(s.motion.at((b * BLOCK) as f64 / RATE)));
            }
        }
        // Margin for smoothed paths overshooting the block-rate ones.
        let max_delay = max_r.map(|r| cfg.doppler.max_delay(((r + 2.0) * RATE / cfg.speed) as f32).ceil() as usize + 4);
        let counts = [
            sources.iter().filter(|s| s.direct).count(),
            sources.iter().filter(|s| !s.direct).count(),
        ];
        let bilateral = cfg.bilateral.is_some();
        // Bilateral paths are up to an ear's radius longer.
        let max_delay_r = max_delay[1] + (HEAD_RADIUS * RATE / cfg.speed).ceil() as usize;
        let voices = [
            Voices::new(counts[0], max_delay[0], cfg.motion, false),
            Voices::new(counts[1], if bilateral { max_delay_r } else { max_delay[1] }, cfg.motion, bilateral),
        ];

        // Synthesis lanes: each synthesized source's index among its kind.
        let mut per_kind = [0usize; 4];
        let kind_index = sources
            .iter()
            .map(|s| match SYNTH_KINDS.iter().position(|k| *k == s.kind) {
                Some(k) => {
                    per_kind[k] += 1;
                    per_kind[k] - 1
                }
                None => 0,
            })
            .collect();
        let groups = per_kind.map(|n| n.div_ceil(l));
        let rate = V::splat(RATE as f32);
        let seed = cfg.seed;
        let synth = Synth {
            pink: (0..groups[0])
                .map(|g| pink::<V>(seed.wrapping_mul(1009) + g as u64))
                .collect(),
            brown: (0..groups[1])
                .map(|g| brown::<V>(rate, seed.wrapping_mul(2003) + 101 + g as u64))
                .collect(),
            saw: (0..groups[2]).map(|_| PolySaw::new(rate, V::ZERO)).collect(),
            sine: (0..groups[3]).map(|_| Sine::new(rate, V::ZERO)).collect(),
            rows: groups.map(|g| vec![0.0; BLOCK * g * l]),
            freq: [vec![0.0; groups[2] * l], vec![0.0; groups[3] * l]],
        };

        // Reverb: a 16-line FDN, scaled so a unit send gives a unit-energy W tail.
        let rt = cfg.rt;
        let params = FdnParams::<f32> {
            rt: [1.2 * rt, rt, 0.6 * rt],
            ..FdnParams::room()
        };
        let mut fdn = OwnedFdn::new(Fdn::<R, 2>::new(RATE as u32, &params));
        let tail = (1.2 * rt * RATE as f32) as usize;
        let mut impulse = vec![0.0f32; tail];
        impulse[0] = 1.0;
        let mut ir = vec![0.0f32; tail * N];
        fdn.process_lines(&impulse, &mut ir);
        apply_sn3d_diffuse::<R>(&mut ir, N);
        let w_energy: f32 = ir.iter().step_by(N).map(|v| v * v).sum();
        fdn.reset();

        #[cfg(feature = "thermite-fft")]
        let lanes = if let Some(f) = &cfg.bilateral {
            let mut d = LaneUpols::<V>::new(BLOCK, FILTER, 2 * N, 2);
            let mut buf = vec![0.0f32; d.buffer_len()];
            f.load_into(&mut d, &mut buf);
            Some((BusDecoder::Lanes(Box::new(d)), buf))
        } else if cfg.lanedec {
            let mut d = LaneUpols::<V>::new(BLOCK, FILTER, N, 2);
            let mut buf = vec![0.0f32; d.buffer_len()];
            for ear in 0..2 {
                for c in 0..N {
                    d.set_ir(&mut buf, ear, c, &cfg.filters[(ear * N + c) * FILTER..][..FILTER]);
                }
            }
            Some((BusDecoder::Lanes(Box::new(d)), buf))
        } else {
            None
        };
        #[cfg(not(feature = "thermite-fft"))]
        let lanes = None;
        let (dec, dec_buf) = if let Some(lanes) = lanes {
            lanes
        } else if let Some(f) = &cfg.bilateral {
            let mut d = MimoUpols::<V, _>::new(RealFft::new(2 * BLOCK), BLOCK, FILTER, 2 * N, 2);
            let mut buf = vec![0.0f32; d.buffer_len()];
            f.load_into(&mut d, &mut buf);
            (BusDecoder::Full(Box::new(d)), buf)
        } else if cfg.symmetric {
            let mut d = MidSideDecoder::<V, _>::new(N, BLOCK, FILTER, || RealFft::new(2 * BLOCK));
            let mut buf = vec![0.0f32; d.buffer_len()];
            d.set_filters(&mut buf, &cfg.filters[..N * FILTER], FILTER);
            (BusDecoder::MidSide(Box::new(d)), buf)
        } else {
            let mut d = MimoUpols::<V, _>::new(RealFft::new(2 * BLOCK), BLOCK, FILTER, N, 2);
            let mut buf = vec![0.0f32; d.buffer_len()];
            set_filters(&mut d, &mut buf, &cfg.filters, FILTER);
            (BusDecoder::Full(Box::new(d)), buf)
        };

        // Direct banks: delays up to the HRIR onsets.
        let onset = cfg.grid.max_delay().ceil() as usize + 4;
        let banks: Vec<_> = (0..voices[0].chains.len())
            .map(|_| {
                let mut bank = DirectBank::<V>::new(DIRECT_TAPS, onset);
                bank.crossfade = cfg.crossfade;
                let buf = vec![0.0f32; bank.buffer_len()];
                (bank, buf)
            })
            .collect();

        // Reverb send: Barron's law with the room's critical distance as the 1 m send, so
        // direct and reverberant energy meet near `critical_distance`, then offset by
        // `wet_db` (0 = that physical level, negative = drier).
        let rc = critical_distance(cfg.volume, cfg.rt as f64, 1.0, cfg.speed);
        let wet = 10f64.powf(cfg.wet_db as f64 / 20.0);
        let bus_groups = voices[1].chains.len();
        Self {
            cfg,
            slots: vec![None; sources.len()],
            kind_index,
            bursts: sources
                .iter()
                .map(|s| s.every.map(|(e, o, l)| [e, o, l].map(|v| (v * RATE) as usize)))
                .collect(),
            tick: 0,
            law: DistanceLaw::SoftInverse {
                reference: 1.0,
                soft: 0.1,
                rolloff: 1.0,
            },
            send_law: ReverbSend::Barron {
                gain: (wet / rc) as f32,
                t60: cfg.rt,
                speed: cfg.speed as f32,
            },
            synth,
            voices,
            enc: Encoder::new(),
            w_from: vec![0.0; bus_groups * l * N],
            w_to: vec![0.0; bus_groups * l * N],
            w_scratch: vec![0.0; l * N],
            bilateral,
            w_from_r: vec![0.0; if bilateral { bus_groups * l * N } else { 0 }],
            w_to_r: vec![0.0; if bilateral { bus_groups * l * N } else { 0 }],
            bus_r: vec![0.0; if bilateral { BLOCK * N } else { 0 }],
            bus2: vec![0.0; if bilateral { 2 * BLOCK * N } else { 0 }],
            bank_idle: vec![usize::MAX / 2; banks.len()],
            bank_tail: onset + DIRECT_TAPS + 4,
            banks,
            hrir: [vec![0.0; DIRECT_TAPS], vec![0.0; DIRECT_TAPS]],
            fdn,
            reverb_gain: 1.0 / w_energy.sqrt(),
            send: vec![0.0; BLOCK],
            lines: vec![0.0; BLOCK * N],
            bus: vec![0.0; BLOCK * N],
            rbus: vec![0.0; BLOCK * N],
            table: ShRotation::new(),
            rot: Rotator::new(),
            dec,
            dec_buf,
            block_out: vec![0.0; 2 * BLOCK],
            out: Vec::with_capacity(2 * cfg.total),
            times: [0.0; STAGES.len()],
        }
    }

    /// Writes source `s`'s dry samples (before distance) for the block starting at sample
    /// `n0` into lane `lane` of `rows` (`[T][lanes]`).
    #[inline(always)]
    fn stage_dry(&self, s: usize, n0: usize, rows: &mut [f32], lane: usize) {
        let src = &self.cfg.sources[s];
        let lanes = rows.len() / BLOCK;
        let kind = SYNTH_KINDS.iter().position(|k| *k == src.kind);
        // Burst phase at the block's first sample, then stepped per sample.
        let mut m = match self.bursts[s] {
            Some([every, offset, _]) if n0 >= offset => Some((n0 - offset) % every),
            _ => None,
        };
        for t in 0..BLOCK {
            let n = n0 + t;
            let (gate, phase) = match self.bursts[s] {
                _ if n >= self.cfg.play => (0.0, 0),
                None => (1.0, n),
                Some([every, offset, len]) => {
                    if n < offset {
                        (0.0, 0)
                    } else {
                        let p: usize = m.unwrap_or_default();
                        m = Some(if p + 1 == every { 0 } else { p + 1 });
                        let gate = if src.kind == Kind::Knock {
                            1.0
                        } else if p >= len {
                            0.0
                        } else {
                            p.min(len - p).min(EDGE) as f32 / EDGE as f32
                        };
                        (gate, p)
                    }
                }
            };
            rows[t * lanes + lane] = if gate == 0.0 {
                0.0
            } else {
                match kind {
                    None => self.cfg.knock.get(phase).copied().unwrap_or(0.0),
                    Some(k) => {
                        let kl = self.synth.rows[k].len() / BLOCK;
                        gate * self.synth.rows[k][t * kl + self.kind_index[s]]
                    }
                }
            };
        }
    }

    /// Source `s`'s oscillator frequency at time `t` (s).
    fn frequency(&self, s: usize, t: f64) -> f32 {
        let src = &self.cfg.sources[s];
        let (f0, f1, period) = src.pitch;
        let offset = src.every.map_or(0.0, |e| e.1);
        let u = (t - offset).rem_euclid(period) / period;
        (f0 * (f1 / f0).powf(u)) as f32
    }
}

/// `elapsed` since `clock`, restarting it.
#[inline(always)]
fn lap(clock: &mut Instant) -> f64 {
    let now = Instant::now();
    let dt = (now - *clock).as_secs_f64();
    *clock = now;
    dt
}

/// Per sample, lanes = voices: the reverb send ramped from `send[0]` to `send[1]` across
/// the block, summed over voices into `out`. With `scale`, the rows are multiplied by the
/// gain ramped from `gain[0]` to `gain[1]` (the direct path's distance gain, since bus voices
/// carry theirs in the encoder weights).
#[inline(always)]
fn gain_and_send<V: FloatVector<Element = f32>>(
    rows: &mut [f32],
    gain: [V; 2],
    send: [V; 2],
    out: &mut [f32],
    scale: bool,
) {
    let l = V::LANES;
    let dt = V::splat(1.0 / (rows.len() / l) as f32);
    let (dg, ds) = ((gain[1] - gain[0]) * dt, (send[1] - send[0]) * dt);
    let mut j = V::ZERO;
    for (row, o) in rows.chunks_exact_mut(l).zip(out.iter_mut()) {
        j += V::ONE;
        let x = V::from_slice(row);
        *o += (x * ds.mul_adde(j, send[0])).sum_elements();
        if scale {
            (x * dg.mul_adde(j, gain[0])).copy_to_slice(row);
        }
    }
}

/// One block of the scene, appended to `e.out`.
#[thermite::dispatch(V)]
fn render_block<V, F, R>(e: &mut Engine<'_, V, F, R>, b: usize)
where
    V: FloatVectorWithBits<Element = f32> + RealSpecialMath + TranscendentalMath + TranscendentalMathWithPolicy + LaneVec,
    <V::Bits as GenericVector>::Element: num_traits::NumCast,
    V::Bits: VectorIndices<V>,
    F: FloatVector<Element = f32>,
    R: FloatVectorWithBits<Element = f32> + TranscendentalMath,
    <R::Bits as GenericVector>::Element: num_traits::NumCast,
    <R::Unsigned as GenericVector>::Element: num_traits::NumCast,
    R::Bits: VectorIndices<R>,
{
    type P = DefaultAudioPolicy;
    let l = V::LANES;
    let cfg = e.cfg;
    let speed = cfg.speed;
    let t0 = b * BLOCK;
    let (ts, te) = (t0 as f64 / RATE, (t0 + BLOCK) as f64 / RATE);
    let mut clock = Instant::now();

    // 1. Control. Spawn new voices: clear the lane's delay history (a previous voice's
    // audio must not replay), start at the time of flight, not a glide from zero, and
    // give the lane's smoother its mode and first snapshot.
    let snapshot = |src: &Source, at: i64| {
        let t = at as f64 / RATE;
        let velocity = src.motion.velocity(t).map(|v| v.map(|x| x as f32));
        Snapshot {
            at,
            position: src.motion.at(t).map(|x| x as f32),
            velocity,
        }
    };
    for (s, src) in cfg.sources.iter().enumerate() {
        if e.slots[s].is_some() || ts < src.start {
            continue;
        }
        let v = &mut e.voices[usize::from(!src.direct)];
        let Some(slot) = v.pool.spawn() else { continue };
        e.slots[s] = Some(slot);
        let p = src.motion.at(ts);
        let r = norm(p).max(cfg.min_r);
        if e.bilateral && !src.direct {
            // Each ear's distance, head frame (left ear at +radius on y).
            let hs = head(ts);
            let hp = [0, 1, 2].map(|k| hs[k][0] * p[0] + hs[k][1] * p[1] + hs[k][2] * p[2]);
            for (ear, side) in [(0, 1.0), (1, -1.0)] {
                let re = norm([hp[0], hp[1] - side * HEAD_RADIUS, hp[2]]).max(cfg.min_r);
                let chains = if ear == 0 { &mut v.chains } else { &mut v.chains_r };
                let (line, buf) = chains[slot.group].0.parts();
                line.clear_lane(buf, slot.lane);
                line.snap_lane(slot.lane, cfg.doppler.delay_scalar((re * RATE / speed) as f32));
            }
        } else {
            let (line, buf) = v.chains[slot.group].0.parts();
            line.clear_lane(buf, slot.lane);
            line.snap_lane(slot.lane, cfg.doppler.delay_scalar((r * RATE / speed) as f32));
        }
        let m = &mut v.motion[slot.group];
        m.reset_lane(slot.lane);
        m.set_mode(slot.lane, cfg.force.unwrap_or(src.mode));
        m.push(slot.lane, snapshot(src, t0 as i64));
    }
    // Physics: every update due by this block's start reaches the audio side now.
    while tick_at(e.tick, cfg.hz) <= t0 as i64 {
        let at = tick_at(e.tick, cfg.hz);
        for (s, src) in cfg.sources.iter().enumerate() {
            let Some(slot) = e.slots[s] else { continue };
            e.voices[usize::from(!src.direct)].motion[slot.group].push(slot.lane, snapshot(src, at));
        }
        e.tick += 1;
    }
    for v in &mut e.voices {
        v.blocks.clear();
        for m in &mut v.motion {
            v.blocks.push(m.update(BLOCK));
        }
    }
    // Smoothed positions at the block's end, world and head frame.
    let h = head(te);
    for v in &mut e.voices {
        v.clear_control();
    }
    for (s, src) in cfg.sources.iter().enumerate() {
        let Some(slot) = e.slots[s] else { continue };
        let v = &mut e.voices[usize::from(!src.direct)];
        let i = slot.group * l + slot.lane;
        let block = &v.blocks[slot.group];
        let p = [0, 1, 2].map(|c| block.position[c].extractv(slot.lane) as f64);
        let target = [0, 1, 2].map(|c| block.target[c].extractv(slot.lane) as f64);
        let r = norm(p).max(cfg.min_r);
        let d = p.map(|x| x / r);
        v.r[i] = r as f32;
        v.rt[i] = norm(target).max(cfg.min_r) as f32;
        v.level[i] = src.level as f32;
        v.cap[i] = src.spread.to_radians().cos() as f32;
        for k in 0..3 {
            v.world[k][i] = d[k] as f32;
            v.head[k][i] = (h[k][0] * d[0] + h[k][1] * d[1] + h[k][2] * d[2]) as f32;
        }
        if !v.pos[0].is_empty() {
            // Head-frame positions (the motion's target at this block's head too), at
            // least `min_r` from the centre.
            let rt = norm(target).max(cfg.min_r);
            for k in 0..3 {
                v.pos[k][i] = (r * (h[k][0] * d[0] + h[k][1] * d[1] + h[k][2] * d[2])) as f32;
                let t = (h[k][0] * target[0] + h[k][1] * target[1] + h[k][2] * target[2]) * rt / norm(target).max(1e-30);
                v.pos_t[k][i] = t as f32;
            }
        }
    }
    // Per voice group: delay target, air, gain, send, bus weights.
    for (class, v) in e.voices.iter_mut().enumerate() {
        for g in 0..v.chains.len() {
            let at = g * l;
            let r = V::from_slice(&v.r[at..][..l]);
            let level = V::from_slice(&v.level[at..][..l]);
            // The delay heads for the motion's target over its ramp (a Hold voice keeps
            // one pitch across the physics interval). Teleports come from the motion.
            let rt = V::from_slice(&v.rt[at..][..l]);
            let m = &v.blocks[g];
            let air = cfg.air.coefs_p::<V, P>(r);
            // Bilateral bus: each ear's own delay (its distance) and air filter, and its
            // direction from that ear.
            let ears = if class == 1 && e.bilateral {
                let radius = V::splat(HEAD_RADIUS as f32);
                let p = [0, 1, 2].map(|k| V::from_slice(&v.pos[k][at..][..l]));
                let pt = [0, 1, 2].map(|k| V::from_slice(&v.pos_t[k][at..][..l]));
                let now = ear_paths(p[0], p[1], p[2], radius);
                let to = ear_paths(pt[0], pt[1], pt[2], radius);
                let dl = cfg.doppler.delay(delay_samples(to[0].distance, RATE as f32, speed as f32));
                let dr = cfg.doppler.delay(delay_samples(to[1].distance, RATE as f32, speed as f32));
                v.chains[g].0.parts().0.set_target_with(dl, BLOCK, m.ramp, m.teleport);
                v.chains_r[g].0.parts().0.set_target_with(dr, BLOCK, m.ramp, m.teleport);
                v.chains_r[g].1.ramp(air, BLOCK);
                Some(now)
            } else {
                let target = cfg.doppler.delay(delay_samples(rt, RATE as f32, speed as f32));
                v.chains[g]
                    .0
                    .parts()
                    .0
                    .set_target_with(target, BLOCK, m.ramp, m.teleport);
                None
            };
            v.chains[g].1.ramp(air, BLOCK);
            let gain = e.law.gain_p::<V, P>(r) * level;
            v.gain[g] = [v.gain[g][1], gain];
            v.send[g] = [v.send[g][1], e.send_law.gain_p::<V, P>(r) * level];
            if class == 1 {
                let cap = inside_cap(r, INSIDE, V::from_slice(&v.cap[at..][..l]));
                let mut degree = cap_gains::<V, L, N>(cap, true);
                for d in degree.iter_mut().take(L + 1) {
                    *d *= gain;
                }
                if let Some([le, re]) = ears {
                    e.enc
                        .encode_scaled(le.x, le.y, le.z, &degree, &mut e.w_to[at * N..][..l * N]);
                    e.enc
                        .encode_scaled(re.x, re.y, re.z, &degree, &mut e.w_to_r[at * N..][..l * N]);
                } else {
                    let dir = [0, 1, 2].map(|k| V::from_slice(&v.world[k][at..][..l]));
                    e.enc
                        .encode_scaled(dir[0], dir[1], dir[2], &degree, &mut e.w_to[at * N..][..l * N]);
                }
            }
        }
    }
    // Direct voices: head-relative HRIRs and onset delays, reached over this block.
    for (s, src) in cfg.sources.iter().enumerate() {
        let (Some(slot), true) = (e.slots[s], src.direct) else {
            continue;
        };
        let i = slot.group * l + slot.lane;
        let dir = [0, 1, 2].map(|k| e.voices[0].head[k][i]);
        let [hl, hr] = &mut e.hrir;
        let delays = cfg.grid.lookup(dir, hl, hr);
        let (bank, buf) = &mut e.banks[slot.group];
        bank.set(buf, slot.lane, hl, hr, delays);
        bank.set_shelves(slot.lane, cfg.near.shelves(e.voices[0].r[i], dir));
    }
    e.times[0] += lap(&mut clock);

    // 2. Synthesis: oscillator frequencies at the block's middle, then every node group.
    let tm = (ts + te) / 2.0;
    for (s, src) in cfg.sources.iter().enumerate() {
        let k = match src.kind {
            Kind::Saw => 0,
            Kind::Sine => 1,
            _ => continue,
        };
        e.synth.freq[k][e.kind_index[s]] = e.frequency(s, tm);
    }
    for k in 0..2 {
        let (freq, rows) = (&e.synth.freq[k], &mut e.synth.rows[2 + k]);
        for row in rows.chunks_exact_mut(freq.len().max(1)) {
            row.copy_from_slice(freq);
        }
    }
    process_block::<V, _>(&mut e.synth.pink, &mut e.synth.rows[0]);
    process_block::<V, _>(&mut e.synth.brown, &mut e.synth.rows[1]);
    process_block::<V, _>(&mut e.synth.saw, &mut e.synth.rows[2]);
    process_block::<V, _>(&mut e.synth.sine, &mut e.synth.rows[3]);
    // Stage each live voice into its path's rows (free lanes stay silent).
    for v in &mut e.voices {
        for rows in &mut v.rows {
            rows.fill(0.0);
        }
    }
    for (s, src) in cfg.sources.iter().enumerate() {
        let Some(slot) = e.slots[s] else { continue };
        let class = usize::from(!src.direct);
        let mut rows = core::mem::take(&mut e.voices[class].rows[slot.group]);
        e.stage_dry(s, t0, &mut rows, slot.lane);
        e.voices[class].rows[slot.group] = rows;
    }
    e.times[1] += lap(&mut clock);

    // 3. Voices: propagation delay then air absorption, in place, then gains and sends.
    e.send.fill(0.0);
    for (class, v) in e.voices.iter_mut().enumerate() {
        for g in 0..v.chains.len() {
            // Bilateral: the right ear's chain on a copy of the dry rows.
            if g < v.chains_r.len() {
                v.rows_r[g].copy_from_slice(&v.rows[g]);
                process_block::<V, _>(&mut v.chains_r[g..g + 1], &mut v.rows_r[g]);
            }
            process_block::<V, _>(&mut v.chains[g..g + 1], &mut v.rows[g]);
            gain_and_send::<V>(&mut v.rows[g], v.gain[g], v.send[g], &mut e.send, class == 0);
        }
    }
    e.times[2] += lap(&mut clock);

    // 4. Encode the bus voices (world frame), weights ramped from the last block.
    e.bus.fill(0.0);
    let bus = &e.voices[1];
    for g in 0..bus.chains.len() {
        let w = g * l * N..(g + 1) * l * N;
        encode_block_ramped::<F>(
            &e.w_from[w.clone()],
            &e.w_to[w],
            &bus.rows[g],
            &mut e.bus,
            &mut e.w_scratch,
        );
    }
    e.w_from.copy_from_slice(&e.w_to);
    // Bilateral: the right ear's bus (the one above is the left's, head frame).
    if e.bilateral {
        e.bus_r.fill(0.0);
        for g in 0..bus.chains_r.len() {
            let w = g * l * N..(g + 1) * l * N;
            encode_block_ramped::<F>(
                &e.w_from_r[w.clone()],
                &e.w_to_r[w],
                &bus.rows_r[g],
                &mut e.bus_r,
                &mut e.w_scratch,
            );
        }
        e.w_from_r.copy_from_slice(&e.w_to_r);
    }
    e.times[3] += lap(&mut clock);

    // 5. Reverb: one FDN line per bus channel at SN3D diffuse gains.
    e.fdn.process_lines(&e.send, &mut e.lines);
    apply_sn3d_diffuse::<R>(&mut e.lines, N);
    let gain = F::splat(e.reverb_gain);
    for (o, x) in e.bus.as_chunks_mut::<N>().0.iter_mut().zip(e.lines.as_chunks::<N>().0) {
        F::from_slice(x).mul_adde(gain, F::from_slice(o)).copy_to_slice(o);
    }
    if e.bilateral {
        for (o, x) in e.bus_r.as_chunks_mut::<N>().0.iter_mut().zip(e.lines.as_chunks::<N>().0) {
            F::from_slice(x).mul_adde(gain, F::from_slice(o)).copy_to_slice(o);
        }
    }
    e.times[4] += lap(&mut clock);

    // 6. World to head frame (bilateral buses are encoded in the head frame already):
    // both ears interleaved `[T][2N]`, left first.
    if e.bilateral {
        for (t, o) in e.bus2.as_chunks_mut::<{ 2 * N }>().0.iter_mut().enumerate() {
            o[..N].copy_from_slice(&e.bus[t * N..][..N]);
            o[N..].copy_from_slice(&e.bus_r[t * N..][..N]);
        }
    } else {
        e.rot.set(e.table.matrix(h.map(|row| row.map(|v| v as f32))));
        e.rot.process(&e.bus, &mut e.rbus);
    }
    e.times[5] += lap(&mut clock);

    // 7. Binaural decode of the bus (whole blocks: no added latency).
    let input = if e.bilateral { &e.bus2 } else { &e.rbus };
    match &mut e.dec {
        BusDecoder::MidSide(d) => d.process(&mut e.dec_buf, input, &mut e.block_out),
        BusDecoder::Full(d) => d.process(&mut e.dec_buf, input, &mut e.block_out),
        #[cfg(feature = "thermite-fft")]
        BusDecoder::Lanes(d) => d.process(&mut e.dec_buf, input, &mut e.block_out),
    }
    e.times[6] += lap(&mut clock);

    // 8. Direct voices, added to the decoded bus.
    for (g, (bank, buf)) in e.banks.iter_mut().enumerate() {
        // A bank with no voice since its memory rang out adds silence: skip it.
        let idle = &mut e.bank_idle[g];
        *idle = if e.voices[0].pool.occupied(g) != 0 {
            0
        } else {
            idle.saturating_add(BLOCK)
        };
        if *idle > e.bank_tail {
            continue;
        }
        bank.process(buf, &e.voices[0].rows[g], &mut e.block_out);
    }
    e.out.extend_from_slice(&e.block_out);
    e.times[7] += lap(&mut clock);
}

/// SADIE II D1 (Copyright 2018, University of York, Apache 2.0), packed as in
/// `binaural_decode`.
const SADIE_II_D1: &[u8] = include_bytes!("data/sadie_ii_d1_48k_merge127.hrtp");

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let output = args
        .get(1)
        .filter(|a| !a.contains(':') && *a != "bilateral" && *a != "lanedec")
        .map_or_else(|| PathBuf::from("renders/spatial_scene.wav"), PathBuf::from);
    let option = |name: &str| {
        args.iter()
            .skip(1)
            .find_map(|a| a.strip_prefix(name))
            .and_then(|v| v.parse::<f64>().ok())
    };
    let which = args
        .iter()
        .skip(1)
        .find_map(|a| a.strip_prefix("scene:"))
        .unwrap_or("full");
    if which != "full" && which != "siren" {
        return Err(format!("scene:{which}: expected full or siren").into());
    }
    let siren = which == "siren";
    let dur = option("dur:").unwrap_or(if siren { 24.0 } else { 20.0 }).max(1.0);
    let pass_speed = option("speed:").unwrap_or(25.0);
    let pass_offset = option("offset:").unwrap_or(10.0);
    let temp = option("temp:").unwrap_or(20.0);
    let rh = option("rh:").unwrap_or(50.0).clamp(0.0, 100.0);
    let seed = option("seed:").unwrap_or(1.0) as u64;
    let hz = option("hz:").unwrap_or(60.0).max(1.0);
    let rt = option("rt:").unwrap_or(RT as f64).max(0.05) as f32;
    let volume = option("volume:").unwrap_or(VOLUME).max(1.0);
    let wet_db = option("wet:").unwrap_or(WET_DB as f64) as f32;
    // `doppler:K` exaggerates Doppler K times. `near:M` > 0 limits it to within about M
    // metres (time of flight off by under (K - 1) M / c), else uniform (all distances).
    let min_r = option("min_r:").unwrap_or(MIN_R).max(0.01);
    let crossfade = match args
        .iter()
        .skip(1)
        .find_map(|a| a.strip_prefix("xfade:"))
        .unwrap_or("sample")
    {
        "sample" => Crossfade::Sample,
        "tile" => Crossfade::Tile,
        w => return Err(format!("xfade:{w}: expected sample or tile").into()),
    };
    let scale = option("doppler:").unwrap_or(1.0).max(0.0) as f32;
    let doppler = match option("near:") {
        Some(m) if m > 0.0 => {
            DopplerScale::near(scale, m as f32, RATE as f32, speed_of_sound(temp, rh, 101.325) as f32)
        }
        _ => DopplerScale::uniform(scale),
    };
    let word = args
        .iter()
        .skip(1)
        .find_map(|a| a.strip_prefix("motion:"))
        .unwrap_or("mixed");
    let mut motion = MotionConfig::new(RATE as f32, hz as f32);
    let force = match word {
        "mixed" => None,
        "interpolate" => Some(MotionMode::Interpolate),
        "extrapolate" => Some(MotionMode::Extrapolate),
        "hold" => Some(MotionMode::Hold),
        // The unsmoothed staircase: each block ramps to the newest snapshot (Hold with no
        // interval), for A/B listening.
        "stair" => {
            motion.interval = 0.0;
            Some(MotionMode::Hold)
        }
        w => return Err(format!("motion:{w}: expected mixed, interpolate, extrapolate, hold or stair").into()),
    };

    // The sample (the knock, or `sample:PATH`), mono at 48 kHz, peak 1.
    let default_path = if siren {
        "renders/siren.wav"
    } else {
        "renders/knock_trim.wav"
    };
    let path = args
        .iter()
        .skip(1)
        .find_map(|a| a.strip_prefix("sample:"))
        .unwrap_or(default_path);
    let mut reader = hound::WavReader::open(path).map_err(|e| format!("{path}: {e}"))?;
    let spec = reader.spec();
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()?
        }
    };
    let ch = spec.channels as usize;
    let mono: Vec<f64> = raw
        .chunks_exact(ch)
        .map(|f| f.iter().map(|&v| v as f64).sum::<f64>() / ch as f64)
        .collect();
    let mono = if spec.sample_rate as f64 == RATE {
        mono
    } else {
        resample(&mono, spec.sample_rate as f64, RATE)
    };
    let peak = mono.iter().fold(0.0f64, |p, v| p.max(v.abs())).max(1e-9);
    let knock: Vec<f32> = mono.iter().map(|&v| (v / peak) as f32).collect();

    // HRIRs: MagLS bus filters and the direct path's gridded minimum-phase set.
    let start = Instant::now();
    let hrtf = hrtf_pack::decode(SADIE_II_D1)?;
    let angles: Vec<(f64, f64)> = hrtf.directions().map(|(az, el)| (az as f64, el as f64)).collect();
    let ear = |e: usize| -> Vec<f64> { (0..hrtf.len()).flat_map(|m| hrtf.ir_f32(m, e).map(f64::from)).collect() };
    let set =
        HrirSet::from_spherical_degrees(&angles, ear(0), ear(1), hrtf.taps, hrtf.sample_rate as f64).resampled_to(RATE);
    let filters = magls::<thermite::backend::scalar::f64x4, L, N>(
        &set.as_hrirs(),
        &MagLs::new(FILTER),
        &mut RealFft::<f64>::new(2 * set.taps.max(FILTER).next_power_of_two()),
    );
    let symmetric = symmetry_error(&filters, N, FILTER) < 1e-6;
    let grid = DirectHrtf::new(
        &set.as_hrirs(),
        DIRECT_TAPS,
        &mut RealFft::<f64>::new(8 * set.taps.next_power_of_two()),
    )
    .grid();
    let speed = speed_of_sound(temp, rh, 101.325);
    // Bilateral MagLS, designed at the machine's best f64 vectors.
    let bilateral = if args.iter().skip(1).any(|a| a == "bilateral") {
        let params = MagLs {
            bilateral: Some(Bilateral {
                radius: HEAD_RADIUS,
                speed_of_sound: speed,
            }),
            ..MagLs::new(FILTER)
        };
        let h = set.as_hrirs();
        let mut fft = RealFft::<f64>::new(2 * set.taps.max(FILTER).next_power_of_two());
        let f = thermite::dispatch_dyn!(for<S> |h: &thermite_audio::spatial::binaural::Hrirs<'_>,
                                               params: &MagLs,
                                               fft: &mut RealFft<f64>|
                 -> DecoderFilters<f64> {
            params.design::<Vector<<S as SizedSimd<f64, i64, u64>>::fxN>, L, N>(h, fft)
        });
        Some(f.to_f32())
    } else {
        None
    };
    let hrtf_ms = start.elapsed().as_secs_f64() * 1e3;
    let lanedec = args.iter().skip(1).any(|a| a == "lanedec");
    if lanedec && cfg!(not(feature = "thermite-fft")) {
        return Err("lanedec needs feature thermite-fft".into());
    }
    if cfg!(feature = "thermite-fft") && (lanedec || bilateral.is_some()) {
        println!("decode: LaneUpols (bus channels in lanes, batched FFTs)");
    }
    if bilateral.is_some() {
        println!("bilateral: bus voices on one {N}-channel bus per ear (head frame, per-ear delays), {}-channel decode", 2 * N);
    }

    // Air at this weather.
    let start = Instant::now();
    let air = AirTable::<3>::new(RATE, temp, rh, 101.325);
    let air_ms = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    let near = NearField::new(RATE, HEAD_RADIUS, SADIE_DISTANCE, min_r, speed);
    let near_ms = start.elapsed().as_secs_f64() * 1e3;
    println!(
        "init: HRTF designs {hrtf_ms:.0} ms ({}), air table {air_ms:.0} ms, near-field shelves {near_ms:.0} ms; {temp} C, {rh} % RH: c = {speed:.2} m/s",
        if bilateral.is_some() {
            "bilateral"
        } else if lanedec {
            "full matrix"
        } else if symmetric {
            "mid/side"
        } else {
            "full matrix"
        }
    );

    let sources = if siren {
        siren_scene(dur, pass_speed, pass_offset)
    } else {
        scene()
    };
    println!("motion: positions at {hz} Hz, smoothed per voice ({word})");
    for s in &sources {
        let r0 = norm(s.motion.at(0.0));
        let mode = match force.unwrap_or(s.mode) {
            _ if word == "stair" => "stair",
            MotionMode::Interpolate => "interpolate",
            MotionMode::Extrapolate => "extrapolate",
            MotionMode::Hold => "hold",
        };
        println!(
            "  {:<6} {:<38} r(0) = {r0:>6.1} m  {mode}",
            if s.direct { "direct" } else { "bus" },
            s.name
        );
    }
    let play = (dur * RATE) as usize;
    let total = ((dur + TAIL) * RATE) as usize / BLOCK * BLOCK;
    let cfg = Config {
        sources,
        knock,
        play,
        total,
        speed,
        seed,
        rt,
        volume,
        wet_db,
        doppler,
        min_r,
        crossfade,
        filters: filters.iter().map(|&v| v as f32).collect(),
        symmetric,
        grid,
        near,
        air,
        hz,
        motion,
        force,
        bilateral,
        lanedec,
    };

    let start = Instant::now();
    let rendered = thermite::dispatch_dyn!(for<S> |cfg: &Config| -> Rendered {
        let mut e = Engine::<f32xN, f32x16, f32x8>::new(cfg);
        for b in 0..cfg.total / BLOCK {
            render_block::<f32xN, f32x16, f32x8>(&mut e, b);
        }
        Rendered {
            stereo: e.out,
            times: e.times,
            lanes: f32xN::LANES,
            groups: [e.voices[0].chains.len(), e.voices[1].chains.len()],
        }
    });
    let wall = start.elapsed().as_secs_f64();

    let audio = cfg.total as f64 / RATE;
    let direct = cfg.sources.iter().filter(|s| s.direct).count();
    println!(
        "voices: {} = {direct} direct ({} group(s) of {} lanes) + {} bus ({} group(s)); bus order {L} ({N} ch), FDN 16 lines",
        cfg.sources.len(),
        rendered.groups[0],
        rendered.lanes,
        cfg.sources.len() - direct,
        rendered.groups[1]
    );
    let staged: f64 = rendered.times.iter().sum();
    for (name, t) in STAGES.iter().zip(rendered.times) {
        println!("  {name:<10} {:>8.1} ms  {:>5.1} %", t * 1e3, 100.0 * t / staged);
    }
    println!(
        "rendered {audio:.1} s of audio in {:.0} ms (engine build included): {:.0}x real time",
        wall * 1e3,
        audio / wall
    );

    let peak = rendered.stereo.iter().fold(0.0f32, |p, v| p.max(v.abs()));
    let gain = if peak > 0.0 {
        10f32.powf(-1.0 / 20.0) / peak
    } else {
        1.0
    };
    let mut writer = hound::WavWriter::create(
        &output,
        hound::WavSpec {
            channels: 2,
            sample_rate: RATE as u32,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )?;
    for v in &rendered.stereo {
        writer.write_sample(v * gain)?;
    }
    writer.finalize()?;
    println!(
        "wrote {} (normalized to -1 dBFS, gain {:.1} dB)",
        output.display(),
        20.0 * gain.log10()
    );
    Ok(())
}
