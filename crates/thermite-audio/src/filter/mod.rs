//! Musical filters, one independent filter per lane: the Moog ladder ([`Moog`]),
//! Kellett's resonant [`Rez`], and virtual-analog models: [`Huovilainen`] (nonlinear
//! Moog ladder), [`RkLadder`] (the ladder's ODE by Runge-Kutta), [`DiodeLadder`],
//! [`K35`] (Korg 35 Sallen-Key), [`DiodePairSvf`] and [`PoleMixLadder`] (Oberheim
//! style), [`NlBiquad`] (saturating biquads).
//!
//! The general filters (SVF, biquad, first-order, pinking, FIRs, coefficient ramps,
//! frequency responses) are in [`thermite_dsp::filter`], and filter design in
//! `thermite_dsp::design` (feature `alloc`).
//!
//! Lanes are voices (or channels) and time is the loop: each output sample depends on
//! the previous one, so the parallelism is across signals. Every lane carries its own
//! coefficients, so one vector can hold voices with different cutoffs and resonances.
//!
//! Every filter is a [`Node`](thermite_dsp::node::Node): tuples chain them in series and
//! [`process_block`](thermite_dsp::node::process_block) runs a bank over a `[T][G]` block.

mod diode;
mod huovilainen;
mod k35;
mod moog;
mod nl_biquad;
mod oberheim;
mod rk;
mod rez;

pub use diode::DiodeLadder;
pub use huovilainen::Huovilainen;
pub use k35::K35;
pub use moog::Moog;
pub use nl_biquad::{NlBiquad, NlPlacement};
pub use oberheim::{DiodePairSvf, PoleMixLadder, PoleMode};
pub use rk::RkLadder;
pub use rez::Rez;
