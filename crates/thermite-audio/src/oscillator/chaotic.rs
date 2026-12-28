//! Chaotic oscillators: forward-Euler integrations of the Rossler and Lorenz
//! attractors, one per lane.
//!
//! The input is a frequency in Hz per lane that scales the integration step. The
//! initial `x` is an argument (and `y = z = 1`). Neither state decays toward denormals (the
//! orbits stay on their attractors), so nothing is flushed.

use thermite::const_splat;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::node::Node;

/// Rossler system oscillator: `dx = -y - z`, `dy = x + 0.15 y`,
/// `dz = 0.2 + z (x - 10)`, step `dt = 2.91 hz / fs`, output `0.05757 x`. Its spectrum
/// peaks at multiples of the input frequency.
#[derive(Debug, Clone, Copy)]
pub struct Rossler<V> {
    x: V,
    y: V,
    z: V,
    sample_duration: V,
    x0: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Rossler<V> {
    /// An oscillator starting at `(x, 1, 1)`.
    #[inline(always)]
    pub fn new(sample_rate: V, x: V) -> Self {
        Self {
            x,
            y: V::ONE,
            z: V::ONE,
            sample_duration: V::ONE / sample_rate,
            x0: x,
        }
    }

    /// The state `(x, y, z)`.
    #[inline(always)]
    pub fn state(&self) -> (V, V, V) {
        (self.x, self.y, self.z)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Rossler<V> {
    // z -> (x - 10) z + 0.2 -> FMA into z.
    const LATENCY: usize = 12;
    const FMA_OPS: usize = 8;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        let (x, y, z) = (self.x, self.y, self.z);
        let dx = -y - z;
        let dy = y.mul_adde(const_splat!(ratio <V::Element>: 15 / 100), x);
        let dz = z.mul_adde(
            x - const_splat!(int <V::Element>: 10),
            const_splat!(ratio <V::Element>: 2 / 10),
        );
        let dt = hz * self.sample_duration * const_splat!(ratio <V::Element>: 291 / 100);
        self.x = dx.mul_adde(dt, x);
        self.y = dy.mul_adde(dt, y);
        self.z = dz.mul_adde(dt, z);
        self.x * const_splat!(ratio <V::Element>: 5757 / 100000)
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.x, self.y, self.z) = (self.x0, V::ONE, V::ONE);
    }
}

/// Lorenz system oscillator: `dx = 10 (y - x)`,
/// `dy = x (28 - z) - y`, `dz = x y - (8/3) z`, step `dt = hz / fs`, output `0.05107 x`.
#[derive(Debug, Clone, Copy)]
pub struct Lorenz<V> {
    x: V,
    y: V,
    z: V,
    sample_duration: V,
    x0: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Lorenz<V> {
    /// An oscillator starting at `(x, 1, 1)`.
    #[inline(always)]
    pub fn new(sample_rate: V, x: V) -> Self {
        Self {
            x,
            y: V::ONE,
            z: V::ONE,
            sample_duration: V::ONE / sample_rate,
            x0: x,
        }
    }

    /// The state `(x, y, z)`.
    #[inline(always)]
    pub fn state(&self) -> (V, V, V) {
        (self.x, self.y, self.z)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Lorenz<V> {
    // x, y, z feed each other through two multiplies and an FMA.
    const LATENCY: usize = 12;
    const FMA_OPS: usize = 9;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        let (x, y, z) = (self.x, self.y, self.z);
        let dx = (y - x) * const_splat!(int <V::Element>: 10);
        let rho: V = const_splat!(int <V::Element>: 28);
        let dy = x.mul_sube(rho - z, y);
        let dz = z.mul_adde(const_splat!(ratio <V::Element>: -8 / 3), x * y);
        let dt = hz * self.sample_duration;
        self.x = dx.mul_adde(dt, x);
        self.y = dy.mul_adde(dt, y);
        self.z = dz.mul_adde(dt, z);
        self.x * const_splat!(ratio <V::Element>: 5107 / 100000)
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.x, self.y, self.z) = (self.x0, V::ONE, V::ONE);
    }
}
