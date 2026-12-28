//! Steady state: starting a node as if its first input had always been there.

use thermite::prelude::*;

use super::{Gain, Node};

/// A node with a steady state for a constant input.
///
/// [`settle`](Self::settle) puts the node in the state it reaches after `x` has been its
/// input forever (each lane its own `x`) and returns the output it then produces, so a
/// stream that starts at a nonzero level starts without a transient: the next `tick(x)`
/// returns the same value and leaves the state unchanged. This is `scipy.signal`'s
/// `lfilter_zi` scaled by the first sample, and it is how
/// [`filtfilt`](crate::filter::filtfilt) starts both passes.
///
/// For a filter with a pole at `z = 1` (an integrator) the steady state is not finite.
pub trait Settle<V>: Node<V> {
    /// Sets the steady state for a constant input `x` and returns the steady output.
    fn settle(&mut self, x: V) -> V;
}

#[thermite::no_panic_all]
impl<V: FloatVector> Settle<V> for Gain<V> {
    #[inline(always)]
    fn settle(&mut self, x: V) -> V {
        x * self.0
    }
}

macro_rules! impl_settle_tuple {
    ($($T:ident . $i:tt),+) => {
        #[thermite::no_panic_all]
        impl<V, $($T: Settle<V>),+> Settle<V> for ($($T,)+) {
            #[inline(always)]
            fn settle(&mut self, x: V) -> V {
                $(let x = self.$i.settle(x);)+
                x
            }
        }
    };
}

impl_settle_tuple!(A.0, B.1);
impl_settle_tuple!(A.0, B.1, C.2);
impl_settle_tuple!(A.0, B.1, C.2, D.3);
