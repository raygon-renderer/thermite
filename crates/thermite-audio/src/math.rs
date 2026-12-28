//! Music and hearing helpers, per lane: pitch (MIDI, semitones), SoundFont timecents,
//! tempo, A-weighting and Plomp-Levelt dissonance.
//!
//! Helpers that evaluate a transcendental function
//! come in pairs, `name_p::<P>` and `name` (the default policy), like Thermite's math
//! traits. The general helpers (interpolation, easing, dB conversions, denormal
//! flushing, hashes) are in [`thermite_dsp::math`].

use thermite::const_splat;
use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::{DefaultPolicy, Policy};
use thermite::prelude::*;

/// Plomp-Levelt dissonance between pure tones at `f0` and `f1` Hz, 0...1.
#[inline(always)]
#[thermite::no_panic]
pub fn dissonance_p<V: TranscendentalMathWithPolicy, P: Policy>(f0: V, f1: V) -> V {
    let q = (f0 - f1).abs()
        / f0.min(f1).mul_adde(
            const_splat!(ratio <V::Element>: 21 / 1000),
            const_splat!(int <V::Element>: 19),
        );
    let a: V = const_splat!(ratio <V::Element>: -84 / 100);
    let b: V = const_splat!(ratio <V::Element>: -138 / 100);
    ((a * q).exp_p::<P>() - (b * q).exp_p::<P>()) * const_splat!(ratio <V::Element>: 5531753 / 1000000)
}

/// [`dissonance_p`] under the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn dissonance<V: TranscendentalMathWithPolicy>(f0: V, f1: V) -> V {
    dissonance_p::<V, DefaultPolicy>(f0, f1)
}

/// The maximally dissonant pure frequency above `f` Hz.
#[inline(always)]
#[thermite::no_panic]
pub fn dissonance_max<V: FloatVector>(f: V) -> V {
    f.mul_adde(
        const_splat!(ratio <V::Element>: 10193 / 10000),
        const_splat!(ratio <V::Element>: 174672 / 10000),
    )
}

/// A-weighted amplitude response at `f` Hz, normalized to 1 at 1 kHz.
#[inline(always)]
#[thermite::no_panic]
pub fn a_weight<V: FloatVector>(f: V) -> V {
    let f2 = f * f;
    let c0 = { let c: V = const_splat!(int <V::Element>: 12194); c * c };
    let c1 = { let c: V = const_splat!(ratio <V::Element>: 206 / 10); c * c };
    let c2 = { let c: V = const_splat!(ratio <V::Element>: 1077 / 10); c * c };
    let c3 = { let c: V = const_splat!(ratio <V::Element>: 7379 / 10); c * c };
    let c4: V = const_splat!(ratio <V::Element>: 12589048990582914 / 10000000000000000);
    c4 * c0 * f2 * f2 / ((f2 + c1) * ((f2 + c2) * (f2 + c3)).sqrt() * (f2 + c0))
}

/// Frequency ratio of `x` semitones, `2^(x / 12)`.
#[inline(always)]
#[thermite::no_panic]
pub fn semitone_ratio_p<V: TranscendentalMathWithPolicy, P: Policy>(x: V) -> V {
    (x * const_splat!(ratio <V::Element>: 1 / 12)).exp2_p::<P>()
}

/// [`semitone_ratio_p`] under the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn semitone_ratio<V: TranscendentalMathWithPolicy>(x: V) -> V {
    semitone_ratio_p::<V, DefaultPolicy>(x)
}

/// MIDI note number to Hz, `440 * 2^((x - 69) / 12)`.
#[inline(always)]
#[thermite::no_panic]
pub fn midi_hz_p<V: TranscendentalMathWithPolicy, P: Policy>(x: V) -> V {
    semitone_ratio_p::<V, P>(x - const_splat!(int <V::Element>: 69)) * const_splat!(int <V::Element>: 440)
}

/// [`midi_hz_p`] under the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn midi_hz<V: TranscendentalMathWithPolicy>(x: V) -> V {
    midi_hz_p::<V, DefaultPolicy>(x)
}

/// Timecents to seconds, `2^(tc / 1200)` (the SoundFont 2 envelope time unit: 1200
/// timecents per doubling, 0 = one second).
#[inline(always)]
#[thermite::no_panic]
pub fn timecent_seconds_p<V: TranscendentalMathWithPolicy, P: Policy>(tc: V) -> V {
    (tc * const_splat!(ratio <V::Element>: 1 / 1200)).exp2_p::<P>()
}

/// [`timecent_seconds_p`] under the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn timecent_seconds<V: TranscendentalMathWithPolicy>(tc: V) -> V {
    timecent_seconds_p::<V, DefaultPolicy>(tc)
}

/// Seconds (`> 0`) to timecents, `1200 log2(t)`.
#[inline(always)]
#[thermite::no_panic]
pub fn seconds_timecent_p<V: TranscendentalMathWithPolicy, P: Policy>(t: V) -> V {
    t.log2_p::<P>() * const_splat!(int <V::Element>: 1200)
}

/// [`seconds_timecent_p`] under the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn seconds_timecent<V: TranscendentalMathWithPolicy>(t: V) -> V {
    seconds_timecent_p::<V, DefaultPolicy>(t)
}

/// Beats per minute to Hz.
#[inline(always)]
#[thermite::no_panic]
pub fn bpm_hz<V: FloatVector>(bpm: V) -> V {
    bpm * const_splat!(ratio <V::Element>: 1 / 60)
}
