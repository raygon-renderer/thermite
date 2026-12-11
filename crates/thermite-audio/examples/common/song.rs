//! A short public-domain piece played on Karplus-Strong strings, for examples that need
//! musical input. Include with `#[path = "common/song.rs"] mod song;`.
//!
//! - [`Note`]: one plucked string (onset, pitch, decay, brightness).
//! - [`bach_prelude_c`]: the opening of J. S. Bach's Prelude in C major, BWV 846
//!   (Well-Tempered Clavier I, 1722), as broken chords, ending on a C major chord.
//! - [`power_riff`]: an original power-chord riff (A minor), choked chords, for
//!   distortion.
//! - [`render`]: plucks every note on [`KsString`] lanes and sums them, mono.

#![allow(dead_code)]

use num_traits::NumCast;
use thermite::math::TranscendentalMath;
use thermite::prelude::*;
use thermite_dsp::node::{Borrowed, Node, SliceNode};
use thermite_audio::synths::pluck::KsString;

/// One plucked note.
#[derive(Debug, Clone, Copy)]
pub struct Note {
    /// Onset in seconds.
    pub start: f32,
    /// Fundamental in Hz.
    pub freq: f32,
    /// Seconds for the fundamental to decay 60 dB.
    pub decay: f32,
    /// Pluck brightness: excitation lowpass bandwidth in Hz.
    pub bandwidth: f32,
    /// Pluck point as a fraction of the string.
    pub pick: f32,
    /// Amplitude.
    pub gain: f32,
    /// Seconds the note sounds before it is choked (a 15 ms fade). `decay` lets it ring
    /// out.
    pub length: f32,
}

/// Equal-tempered frequency of MIDI note `n` (A4 = 69 = 440 Hz).
pub fn midi_hz(n: u8) -> f32 {
    440.0 * 2f32.powf((n as f32 - 69.0) / 12.0)
}

/// The prelude's first eleven bars at `bpm` quarter notes per minute, then a final
/// C major chord. Each bar breaks one five-note chord as `1 2 3 4 5 3 4 5`, twice, in
/// sixteenths. The two lowest notes are plucked a little harder (they carry the bass
/// line and ring through the bar, as the held notes do in the score).
pub fn bach_prelude_c(bpm: f32) -> Vec<Note> {
    // MIDI notes, low to high: C4 = 60.
    const BARS: [[u8; 5]; 11] = [
        [60, 64, 67, 72, 76], // C  E  G  C  E
        [60, 62, 69, 74, 77], // C  D  A  D  F
        [59, 62, 67, 74, 77], // B  D  G  D  F
        [60, 64, 67, 72, 76], // C  E  G  C  E
        [60, 64, 69, 76, 81], // C  E  A  E  A
        [60, 62, 66, 69, 74], // C  D  F# A  D
        [59, 62, 67, 74, 79], // B  D  G  D  G
        [59, 60, 64, 67, 72], // B  C  E  G  C
        [57, 60, 64, 67, 72], // A  C  E  G  C
        [50, 57, 62, 66, 72], // D  A  D  F# C
        [55, 59, 62, 67, 71], // G  B  D  G  B
    ];
    const PATTERN: [usize; 8] = [0, 1, 2, 3, 4, 2, 3, 4];
    let sixteenth = 60.0 / bpm / 4.0;
    let mut notes = Vec::new();
    let mut t = 0.0;
    for (b, chord) in BARS.iter().enumerate() {
        for half in 0..2 {
            for (i, &p) in PATTERN.iter().enumerate() {
                let n = chord[p];
                let bass = p < 2;
                let decay = if bass { 3.5 } else { 2.2 };
                notes.push(Note {
                    start: t,
                    freq: midi_hz(n),
                    decay,
                    bandwidth: if bass { 2500.0 } else { 4000.0 },
                    pick: 0.13 + 0.02 * ((b + half + i) % 3) as f32,
                    gain: if bass { 0.9 } else { 0.6 },
                    length: decay,
                });
                t += sixteenth;
            }
        }
    }
    // Final chord, rolled bottom to top.
    for (i, &n) in [48u8, 55, 60, 64, 67, 72].iter().enumerate() {
        notes.push(Note {
            start: t + 0.04 * i as f32,
            freq: midi_hz(n),
            decay: 5.0,
            bandwidth: 3000.0,
            pick: 0.14,
            gain: 0.8,
            length: 5.0,
        });
    }
    notes
}

/// An original power-chord riff in A minor (A5 F5 G5, then A5 C5 D5 E5), as eighth
/// notes at `bpm` quarter notes per minute, twice, ending on a ringing A5. Each chord is
/// root, fifth and octave down-strummed 8 ms apart on bright, long-sustaining strings,
/// choked when the next chord starts, the way a guitarist's fretting hand stops the
/// strings.
pub fn power_riff(bpm: f32) -> Vec<Note> {
    // Roots (MIDI, E2 = 40) per eighth note, two bars of eight.
    const ROOTS: [u8; 16] = [
        45, 45, 45, 45, 41, 41, 43, 43, // A A A A F F G G
        45, 45, 45, 45, 48, 48, 50, 52, // A A A A C C D E
    ];
    let eighth = 60.0 / bpm / 2.0;
    let mut notes = Vec::new();
    let mut t = 0.0;
    let chord = |t: f32, root: u8, length: f32, accent: bool, notes: &mut Vec<Note>| {
        for (s, n) in [root, root + 7, root + 12].into_iter().enumerate() {
            notes.push(Note {
                start: t + 0.008 * s as f32,
                freq: midi_hz(n),
                decay: 5.0,
                bandwidth: 7000.0,
                pick: 0.1,
                gain: if accent { 1.0 } else { 0.75 },
                length: length - 0.008 * s as f32,
            });
        }
    };
    for _ in 0..2 {
        for (i, &r) in ROOTS.iter().enumerate() {
            chord(t, r, eighth * 0.95, i % 4 == 0, &mut notes);
            t += eighth;
        }
    }
    chord(t, 45, 4.0, true, &mut notes);
    notes
}

/// Samples to the end of the longest-ringing note.
pub fn length(notes: &[Note], sample_rate: u32) -> usize {
    let end = notes.iter().map(|n| n.start + n.decay).fold(0.0f32, f32::max);
    (end * sample_rate as f32).ceil() as usize
}

/// Plucks every note and returns the mono sum ([`length`] samples). Notes run
/// `V::LANES` at a time, one string per lane.
#[thermite::dispatch(V)]
pub fn render<V>(notes: &[Note], sample_rate: u32) -> Vec<f32>
where
    V: FloatVectorWithBits<Element = f32> + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    let fs = sample_rate as f32;
    let mut out = vec![0.0f32; length(notes, sample_rate)];
    let mut buf: Vec<f32> = Vec::new();
    for (c, chunk) in notes.chunks(V::LANES).enumerate() {
        let (mut freq, mut decay, mut pick, mut bw, mut gain) = (V::ONE, V::ONE, V::HALF, V::ONE, V::ZERO);
        let mut stop = V::ZERO;
        for (i, n) in chunk.iter().enumerate() {
            freq = freq.insertv(i, n.freq);
            decay = decay.insertv(i, n.decay);
            pick = pick.insertv(i, n.pick);
            bw = bw.insertv(i, n.bandwidth);
            gain = gain.insertv(i, n.gain);
            stop = stop.insertv(i, n.length * fs);
        }
        // Unused lanes get a valid string at gain 0.
        for i in chunk.len()..V::LANES {
            freq = freq.insertv(i, chunk[0].freq);
        }
        let mut string = KsString::new(V::splat(fs), freq, decay);
        buf.clear();
        buf.resize(string.buffer_len(), 0.0);
        string.excite(&mut buf, 0x5EED + c as u64, V::splat(fs), pick, bw);
        let start: Vec<usize> = chunk.iter().map(|n| (n.start * fs) as usize).collect();
        let ring = chunk.iter().map(|n| (n.decay.min(n.length) * fs) as usize).max().unwrap_or(0);
        // Choke: gain 1 until 15 ms before `length`, then a linear fade to 0.
        let fade = V::splat(1.0 / (0.015 * fs));
        let mut lanes = Borrowed::new(string, &mut buf);
        for t in 0..ring {
            let env = ((stop - V::splat(t as f32)) * fade).min(V::ONE).max(V::ZERO);
            let v = lanes.tick(V::ZERO) * gain * env;
            for (i, &s) in start.iter().enumerate() {
                if let Some(o) = out.get_mut(s + t) {
                    *o += v.extractv(i);
                }
            }
        }
    }
    out
}
