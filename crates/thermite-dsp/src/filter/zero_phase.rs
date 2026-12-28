//! Zero-phase (forward-backward) filtering.

use alloc::vec::Vec;

use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::node::Settle;
use crate::policy::DefaultDspPolicy;

/// Zero-phase filtering, as `scipy.signal.filtfilt` (its default `method="pad"`): `x`
/// (one vector per sample, each lane its own channel) is extended at both ends by its odd
/// reflection (`2 x[0] - x[k]`, `pad` samples), run through `filter` forward, reversed,
/// run again and reversed back, so the response is `$|H|^2$` with no delay.
///
/// Each pass starts from the filter's steady state ([`Settle`]) for the first sample it
/// sees, scipy's `zi` scaled by that sample: a signal that starts at a constant level
/// gets no start-up transient, and the padding absorbs the rest. scipy's default `pad` is
/// three times the filter's order. `filter` itself is not changed, a clone runs.
///
/// # Panics
///
/// If `pad >= x.len()` while `x` is not empty.
#[inline(always)]
pub fn filtfilt<V: FloatVector, N: Settle<V> + Clone>(filter: &N, x: &mut [V], pad: usize) {
    filtfilt_p::<V, N, DefaultDspPolicy>(filter, x, pad);
}

/// [`filtfilt`] with math functions evaluated under policy `P`.
#[thermite::dispatch(V, outline)]
pub fn filtfilt_p<V: FloatVector, N: Settle<V> + Clone, P: Policy>(filter: &N, x: &mut [V], pad: usize) {
    let n = x.len();
    if n == 0 {
        return;
    }
    assert!(pad < n, "pad must be shorter than the signal");
    let mut ext: Vec<V> = Vec::with_capacity(n + 2 * pad);
    let (first, last) = (x[0], x[n - 1]);
    for k in (1..=pad).rev() {
        ext.push((first + first) - x[k]);
    }
    ext.extend_from_slice(x);
    for k in 1..=pad {
        ext.push((last + last) - x[n - 1 - k]);
    }

    let mut f = filter.clone();
    f.settle(ext[0]);
    pass::<V, N, P>(&mut f, &mut ext);
    ext.reverse();
    f.settle(ext[0]);
    pass::<V, N, P>(&mut f, &mut ext);
    ext.reverse();
    x.copy_from_slice(&ext[pad..pad + n]);
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn pass<V: FloatVector, N: Settle<V>, P: Policy>(f: &mut N, buf: &mut [V]) {
    for v in buf.iter_mut() {
        *v = f.tick_p::<P>(*v);
    }
}
