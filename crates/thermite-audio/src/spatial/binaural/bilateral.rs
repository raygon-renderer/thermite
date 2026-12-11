//! Bilateral Ambisonics: one bus per ear, each centred on its ear (Ben-Hur, Alon,
//! Mehra, Rafaely, "Binaural reproduction based on bilateral Ambisonics and ear-aligned
//! HRTFs", IEEE/ACM TASLP 29, 2021; with MagLS, Engel, Goodman, Picinali, "Improving
//! binaural rendering with bilateral Ambisonics and MagLS", DAGA 2021).
//!
//! A head-centred bus at order 3 cannot carry the interaural time difference above
//! about 1.5 kHz: the HRTFs' phase varies too fast across directions. Centring each
//! ear's bus on that ear moves the time difference out of the HRTFs and into the
//! encoding: each source is encoded twice, into the left bus with its direction and
//! delay as seen from the left ear and into the right bus likewise, and each ear's
//! filters ([`MagLs::bilateral`](super::MagLs::bilateral)) are fitted to HRTFs with that
//! ear's propagation phase removed. Engel et al. report the interaural time difference
//! error at order 3 falling from 291 to 30 microseconds, with better lateral and
//! elevation precision.
//!
//! The bus is `2 N` channels, the left ear's `N` then the right ear's, and a decoder
//! sees only its own ear's half. Encoding needs each source's position (synthetic
//! sources), so recorded ambisonics cannot use it, and head rotation means re-encoding
//! from rotated positions rather than rotating the bus.

use thermite::prelude::*;

/// The ears' geometry for bilateral encoding and design: ears at `+-radius` on the y
/// axis (left positive, x front, z up), sound at `speed_of_sound`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bilateral {
    /// Distance from the head centre to each ear, metres.
    pub radius: f64,
    /// Metres per second.
    pub speed_of_sound: f64,
}

impl Bilateral {
    /// 8.75 cm ears (the usual spherical-head radius, and the ear alignment radius of
    /// Ben-Hur et al.), 343 m/s.
    #[inline(always)]
    pub fn new() -> Self {
        Self { radius: 0.0875, speed_of_sound: 343.0 }
    }

    /// The far-field arrival-time offset (seconds) at `ear` (0 left, 1 right) of a plane
    /// wave from unit direction `d`, relative to the head centre: `-radius (d . e) / c`
    /// with `e` the ear's unit axis (negative: the near ear hears it first).
    #[inline(always)]
    pub fn plane_wave_offset(&self, ear: usize, d: [f64; 3]) -> f64 {
        let side = if ear == 0 { 1.0 } else { -1.0 };
        -self.radius * side * d[1] / self.speed_of_sound
    }
}

impl Default for Bilateral {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

/// A source as one ear sees it: unit direction from the ear and distance (metres).
#[derive(Debug, Clone, Copy)]
pub struct EarPath<V> {
    pub x: V,
    pub y: V,
    pub z: V,
    pub distance: V,
}

/// Each ear's view (`[left, right]`) of sources at `(x, y, z)` metres from the head
/// centre (one per lane), for ears at `+-radius` on the y axis: encode the left bus at
/// the left path's direction and delay it by its distance over the speed of sound, the
/// right likewise.
#[inline(always)]
pub fn ear_paths<V: FloatVector>(x: V, y: V, z: V, radius: V) -> [EarPath<V>; 2] {
    [ear_path(x, y - radius, z), ear_path(x, y + radius, z)]
}

/// Direction and distance of `(x, y, z)` from the origin.
#[inline(always)]
fn ear_path<V: FloatVector>(x: V, y: V, z: V) -> EarPath<V> {
    let distance = x.mul_adde(x, y.mul_adde(y, z * z)).sqrt();
    let inv = V::ONE / distance;
    EarPath { x: x * inv, y: y * inv, z: z * inv, distance }
}
