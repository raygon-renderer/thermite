//! Uniformly partitioned many-to-many convolution with input channels in lanes.

use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::mem::{align_of, size_of};

use thermite::math::policy::Policy;
use thermite::prelude::*;
use thermite_complex::{Complex, RealFloatVector};
use thermite_fft::{FftReal, Normalization, Planner, RealPlan, execute_real_generic};

use super::FilterMatrix;
use crate::node::BlockSliceNode;

/// Uniformly partitioned overlap-save convolution from `inputs` inputs to `outputs`
/// outputs, with the inputs in lanes: output `c` is `sum_i x_i * h_{c,i}`. Block `B`,
/// FFT size `2B`, the same results as [`MimoUpols`](super::MimoUpols) up to rounding.
///
/// Inputs are taken `V::LANES` at a time (a group, the last group zero padded). Per
/// block each group's window is transformed once, all lanes together, by the
/// lane-batched real FFT of `thermite-fft`. Each output then multiplies and accumulates
/// every group's frequency-domain delay line against its responses with whole lane
/// vectors, reduces the lanes once per bin, and the outputs (again in lanes) share one
/// batched inverse per `V::LANES` outputs.
///
/// An (output, group) pair whose responses are all zero is skipped, so a filter matrix
/// with a block structure (a bilateral decoder: each ear reads half the inputs) costs
/// only its nonzero blocks, provided each block covers whole groups.
///
/// Frames are time-major: `[T][inputs]` in, `[T][outputs]` out. Response spectra live in
/// the buffer and survive [`reset`](BlockSliceNode::reset). Load them with
/// [`set_ir`](Self::set_ir).
///
/// The buffer is used at the first address in it aligned for `Complex<V>`, so it must
/// stay at the same address (or one with the same alignment offset) between calls, as
/// [`OwnedBlock`](crate::node::OwnedBlock) and [`BorrowedBlock`](crate::node::BorrowedBlock)
/// keep it.
pub struct LaneUpols<V: FloatVector>
where
    V::Element: FftReal,
{
    fwd: RealPlan<V::Element>,
    inv: RealPlan<V::Element>,
    block: usize,
    parts: usize,
    inputs: usize,
    outputs: usize,
    /// Input groups of `V::LANES` channels.
    groups: usize,
    /// Output groups of `V::LANES` channels.
    out_groups: usize,
    /// Delay-line slot holding the newest spectra.
    slot: usize,
    /// `[output][group]`: whether any response in the pair is nonzero.
    active: Vec<bool>,
    _v: PhantomData<V>,
}

/// Region lengths in `Complex<V>` blocks: windows, delay lines, responses, accumulated
/// output spectra, per-bin input sums, time (inverse output and response staging), FFT
/// scratch.
#[derive(Clone, Copy)]
struct Lens {
    windows: usize,
    fdl: usize,
    filters: usize,
    acc: usize,
    sum: usize,
    time: usize,
    scratch: usize,
}

#[thermite::no_panic_all]
impl Lens {
    #[inline(always)]
    fn total(self) -> usize {
        // Saturating, like the region sizes: if any wrapped, `aligned_blocks` rejects it.
        self.windows
            .saturating_add(self.fdl)
            .saturating_add(self.filters)
            .saturating_add(self.acc)
            .saturating_add(self.sum)
            .saturating_add(self.time)
            .saturating_add(self.scratch)
    }
}

/// The node's regions, as `Complex<V>` blocks.
struct Regions<'a, V> {
    windows: &'a mut [Complex<V>],
    fdl: &'a mut [Complex<V>],
    filters: &'a mut [Complex<V>],
    acc: &'a mut [Complex<V>],
    sum: &'a mut [Complex<V>],
    time: &'a mut [Complex<V>],
    scratch: &'a mut [Complex<V>],
}

/// `n` blocks at the first `Complex<V>`-aligned address in `buf`.
#[inline(always)]
fn aligned_blocks<V: FloatVector>(buf: &mut [V::Element], n: usize) -> &mut [Complex<V>] {
    let off = buf.as_ptr().align_offset(align_of::<Complex<V>>());
    // Checked: a wrapped element count would pass a short buffer to `from_raw_parts_mut`.
    let end = match n.checked_mul(2 * V::LANES) {
        Some(e) => e.checked_add(off),
        None => None,
    };
    assert!(
        off != usize::MAX && matches!(end, Some(e) if e <= buf.len()),
        "buffer too short for the convolver"
    );
    // SAFETY: `Complex<V>` is `#[repr(C)] { re: V, im: V }` and `V` is `LANES` elements
    // (asserted in `new`), so `n` blocks are `n 2 LANES` elements, in range and aligned
    // as checked above. Every bit pattern of a float is a valid element.
    unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr().add(off).cast::<Complex<V>>(), n) }
}

/// The elements of `blocks`: block `k` is `[re lanes, im lanes]`.
#[inline(always)]
#[thermite::no_panic]
fn scalars_mut<V: FloatVector>(blocks: &mut [Complex<V>]) -> &mut [V::Element] {
    // SAFETY: as `aligned_blocks`, the other way round.
    unsafe { core::slice::from_raw_parts_mut(blocks.as_mut_ptr().cast::<V::Element>(), blocks.len() * 2 * V::LANES) }
}

#[inline(always)]
#[thermite::no_panic]
fn scalars<V: FloatVector>(blocks: &[Complex<V>]) -> &[V::Element] {
    // SAFETY: as `scalars_mut`.
    unsafe { core::slice::from_raw_parts(blocks.as_ptr().cast::<V::Element>(), blocks.len() * 2 * V::LANES) }
}

impl<V: RealFloatVector> LaneUpols<V>
where
    V::Element: FftReal,
{
    /// A convolver of block `block` for responses up to `ir_len` taps.
    ///
    /// # Panics
    ///
    /// If `inputs` or `outputs` is zero, or `block` is not a power of two.
    // RULE ZERO: construction only; names `V` for its lane count and size, plans FFTs.
    pub fn new(block: usize, ir_len: usize, inputs: usize, outputs: usize) -> Self {
        assert!(inputs > 0 && outputs > 0, "inputs and outputs must be nonzero");
        assert!(block.is_power_of_two(), "block must be a power of two");
        assert_eq!(
            size_of::<V>(),
            V::LANES * size_of::<V::Element>(),
            "vector type must be exactly its lanes"
        );
        let l = V::LANES;
        let (groups, out_groups) = (inputs.div_ceil(l), outputs.div_ceil(l));
        let planner = Planner::<V::Element>::new();
        Self {
            fwd: planner.plan_real_forward(2 * block),
            inv: planner.plan_real_inverse(2 * block).with_normalization(Normalization::Unitary),
            block,
            parts: ir_len.div_ceil(block).max(1),
            inputs,
            outputs,
            groups,
            out_groups,
            slot: 0,
            active: vec![false; outputs * groups],
            _v: PhantomData,
        }
    }

    /// Partitions per response.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn parts(&self) -> usize {
        self.parts
    }

    /// (output, input group) pairs with a nonzero response, the ones the
    /// multiply-accumulate visits.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn active_pairs(&self) -> usize {
        self.active.iter().filter(|&&a| a).count()
    }

    #[inline(always)]
    #[thermite::no_panic]
    fn bins(&self) -> usize {
        self.block + 1
    }

    #[inline(always)]
    #[thermite::no_panic]
    fn lens(&self) -> Lens {
        let (h, bins) = (self.block, self.bins());
        let fdl = self.groups.saturating_mul(self.parts).saturating_mul(bins);
        Lens {
            windows: self.groups.saturating_mul(h),
            fdl,
            filters: self.outputs.saturating_mul(fdl),
            acc: self.out_groups.saturating_mul(bins),
            sum: bins,
            time: h,
            scratch: h,
        }
    }

    #[inline(always)]
    fn regions<'a>(&self, buf: &'a mut [V::Element]) -> Regions<'a, V> {
        let lens = self.lens();
        let all = aligned_blocks::<V>(buf, lens.total());
        let (windows, rest) = all.split_at_mut(lens.windows);
        let (fdl, rest) = rest.split_at_mut(lens.fdl);
        let (filters, rest) = rest.split_at_mut(lens.filters);
        let (acc, rest) = rest.split_at_mut(lens.acc);
        let (sum, rest) = rest.split_at_mut(lens.sum);
        let (time, scratch) = rest.split_at_mut(lens.time);
        Regions {
            windows,
            fdl,
            filters,
            acc,
            sum,
            time,
            scratch,
        }
    }

    /// Loads the response `ir` from input `input` to output `output` (at most `parts() *
    /// B` taps). Unloaded pairs stay zero.
    ///
    /// # Panics
    ///
    /// If `input` or `output` is out of range or `ir` is too long.
    // RULE ZERO: checks and region split; the transforms run in the dispatched
    // `load_ir_lane`.
    pub fn set_ir(&mut self, buf: &mut [V::Element], output: usize, input: usize, ir: &[V::Element]) {
        assert!(
            output < self.outputs && input < self.inputs,
            "input or output out of range"
        );
        let (b, l, bins, parts) = (self.block, V::LANES, self.bins(), self.parts);
        assert!(ir.len() <= parts * b, "impulse response longer than the convolver");
        let (g, lane) = (input / l, input % l);
        let pair = output * self.groups + g;
        let r = self.regions(buf);
        let nonzero = load_ir_lane::<V>(&self.fwd, r, pair * parts * bins, b, parts, lane, ir);
        self.active[pair] = nonzero;
    }
}

impl<V: RealFloatVector> FilterMatrix<V> for LaneUpols<V>
where
    V::Element: FftReal,
{
    #[inline(always)]
    fn set_ir(&mut self, buf: &mut [V::Element], output: usize, input: usize, ir: &[V::Element]) {
        LaneUpols::set_ir(self, buf, output, input, ir);
    }
}

#[thermite::no_panic_all]
impl<V: RealFloatVector> BlockSliceNode<V> for LaneUpols<V>
where
    V::Element: FftReal,
{
    #[inline(always)]
    fn inputs(&self) -> usize {
        self.inputs
    }

    #[inline(always)]
    fn outputs(&self) -> usize {
        self.outputs
    }

    #[inline(always)]
    fn block(&self) -> usize {
        self.block
    }

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        // Slack to reach the first aligned address.
        let slack = align_of::<Complex<V>>() / size_of::<V::Element>();
        self.lens().total().saturating_mul(2 * V::LANES).saturating_add(slack)
    }

    #[inline(always)]
    #[may_panic]
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let (b, i_n, o_n) = (self.block, self.inputs, self.outputs);
        assert_eq!(input.len(), b * i_n, "input must be one block of frames");
        assert_eq!(output.len(), b * o_n, "output must be one block of frames");
        let r = self.regions(buf);
        process_lanes::<V>(self, r, input, output);
        self.slot = if self.slot + 1 == self.parts { 0 } else { self.slot + 1 };
    }

    // `regions` asserts the caller's buffer is long enough.
    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        let r = self.regions(buf);
        scalars_mut::<V>(r.windows).fill(V::Element::ZERO);
        scalars_mut::<V>(r.fdl).fill(V::Element::ZERO);
        scalars_mut::<V>(r.acc).fill(V::Element::ZERO);
        scalars_mut::<V>(r.time).fill(V::Element::ZERO);
        scalars_mut::<V>(r.scratch).fill(V::Element::ZERO);
        self.slot = 0;
    }
}

/// Transforms the partitions of `ir` into lane `lane` of the filter pair starting at
/// `at` in `r.filters`. Returns whether the pair holds a nonzero.
#[thermite::dispatch(V, outline)]
fn load_ir_lane<V: RealFloatVector>(
    fwd: &RealPlan<V::Element>,
    r: Regions<'_, V>,
    at: usize,
    b: usize,
    parts: usize,
    lane: usize,
    ir: &[V::Element],
) -> bool
where
    V::Element: FftReal,
{
    let (l, bins) = (V::LANES, b + 1);
    let pair = &mut r.filters[at..][..parts * bins];
    let spec = &mut r.acc[..bins];
    for p in 0..parts {
        // Partition `p` in lane `lane` of the first `B` samples, zeros elsewhere.
        let stage = scalars_mut::<V>(r.time);
        stage.fill(V::Element::ZERO);
        let taps = &ir[(p * b).min(ir.len())..((p + 1) * b).min(ir.len())];
        for (s, &tap) in taps.iter().enumerate() {
            stage[s * l + lane] = tap;
        }
        execute_real_generic::<Complex<V>>(fwd, r.time, spec, r.scratch);
        let (from, to) = (scalars::<V>(spec), scalars_mut::<V>(&mut pair[p * bins..][..bins]));
        for k in 0..bins {
            to[k * 2 * l + lane] = from[k * 2 * l + lane];
            to[k * 2 * l + l + lane] = from[k * 2 * l + l + lane];
        }
    }
    scalars::<V>(pair).iter().any(|&v| v != V::Element::ZERO)
}

/// One block: window and transform every group, then accumulate, reduce and inverse
/// transform every output.
#[thermite::dispatch(V, outline)]
fn process_lanes<V: RealFloatVector>(node: &LaneUpols<V>, r: Regions<'_, V>, input: &[V::Element], output: &mut [V::Element])
where
    V::Element: FftReal,
{
    let (b, l, bins, parts) = (node.block, V::LANES, node.bins(), node.parts);
    let (i_n, o_n, slot) = (node.inputs, node.outputs, node.slot);

    for g in 0..node.groups {
        let window = &mut r.windows[g * b..][..b];
        let w = scalars_mut::<V>(window);
        // `[sample][lane]`: shift the newer half down, then the new block's frames.
        w.copy_within(b * l.., 0);
        let (first, n) = (g * l, l.min(i_n - g * l));
        for t in 0..b {
            w[(b + t) * l..][..n].copy_from_slice(&input[t * i_n + first..][..n]);
        }
        let spectrum = &mut r.fdl[(g * parts + slot) * bins..][..bins];
        execute_real_generic::<Complex<V>>(&node.fwd, window, spectrum, r.scratch);
    }

    scalars_mut::<V>(r.acc).fill(V::Element::ZERO);
    for c in 0..o_n {
        let h = &r.filters[c * node.groups * parts * bins..][..node.groups * parts * bins];
        let active = &node.active[c * node.groups..][..node.groups];
        // Partitions outer, bins inner: each partition's spectra stream contiguously
        // into per-bin sums that stay in L1. Bins outer would walk every partition per
        // bin, one stream per partition, and falls off a cliff once the responses
        // outgrow the cache.
        let sum = &mut r.sum[..bins];
        for j in 0..bins {
            sum[j] = Complex { re: V::ZERO, im: V::ZERO };
        }
        for (g, &on) in active.iter().enumerate() {
            if !on {
                continue;
            }
            let line = &r.fdl[g * parts * bins..][..parts * bins];
            let resp = &h[g * parts * bins..][..parts * bins];
            let mut p = 0;
            while p + 4 <= parts {
                mac_parts::<V, 4>(line, resp, sum, slot, parts, bins, p);
                p += 4;
            }
            while p < parts {
                mac_parts::<V, 1>(line, resp, sum, slot, parts, bins, p);
                p += 1;
            }
        }
        // Each bin's lanes (the inputs) summed into lane `c % l` of the output group.
        let acc = scalars_mut::<V>(&mut r.acc[(c / l) * bins..][..bins]);
        let lane = c % l;
        for j in 0..bins {
            let o = j * 2 * l + lane;
            acc[o] = sum[j].re.sum_elements();
            acc[o + l] = sum[j].im.sum_elements();
        }
    }

    for og in 0..node.out_groups {
        execute_real_generic::<Complex<V>>(&node.inv, &r.acc[og * bins..][..bins], r.time, r.scratch);
        let time = scalars::<V>(r.time);
        let (first, n) = (og * l, l.min(o_n - og * l));
        for t in 0..b {
            output[t * o_n + first..][..n].copy_from_slice(&time[(b + t) * l..][..n]);
        }
    }
}

/// Partitions `p0 .. p0 + K` of one group into `sum`, every bin: `sum[j] += sum_p
/// X[slot - p][j] H[p][j]` as lane vectors (each sum loaded and stored once per `K`
/// partitions).
#[inline(always)]
#[thermite::no_panic]
fn mac_parts<V: RealFloatVector, const K: usize>(
    line: &[Complex<V>],
    resp: &[Complex<V>],
    sum: &mut [Complex<V>],
    slot: usize,
    parts: usize,
    bins: usize,
    p0: usize,
) {
    let mut xs: [&[Complex<V>]; K] = [&[]; K];
    let mut ys: [&[Complex<V>]; K] = [&[]; K];
    for k in 0..K {
        let p = p0 + k;
        let s = if slot >= p { slot - p } else { slot + parts - p };
        let (Some(x), Some(y)) = (
            line.get(s * bins..).and_then(|x| x.get(..bins)),
            resp.get(p * bins..).and_then(|y| y.get(..bins)),
        ) else {
            return;
        };
        (xs[k], ys[k]) = (x, y);
    }
    let Some(sum) = sum.get_mut(..bins) else {
        return;
    };
    for j in 0..bins {
        let (mut re, mut im) = (sum[j].re, sum[j].im);
        for k in 0..K {
            let (x, y) = (xs[k][j], ys[k][j]);
            re = x.re.mul_adde(y.re, re);
            re = x.im.nmul_adde(y.im, re);
            im = x.re.mul_adde(y.im, im);
            im = x.im.mul_adde(y.re, im);
        }
        sum[j] = Complex { re, im };
    }
}
