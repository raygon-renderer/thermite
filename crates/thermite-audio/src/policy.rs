//! The math policy audio code runs under by default: [`DefaultAudioPolicy`], an alias of
//! [`DefaultDspPolicy`](thermite_dsp::policy::DefaultDspPolicy). [`thermite_dsp::policy`]
//! explains its denormal behavior and how to choose another (read it before shipping:
//! feedback tails are denormal-heavy).

pub use thermite_dsp::policy::DefaultDspPolicy as DefaultAudioPolicy;
