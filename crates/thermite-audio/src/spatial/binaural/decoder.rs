//! Running designed filters: the full filter matrix, or mid/side for symmetric sets.

use alloc::vec::Vec;

use thermite::prelude::*;

use thermite_dsp::conv::{FftBackend, FilterMatrix, MimoUpols};

/// Loads `filters` (`[ear][channel][tap]`, `len` taps, as [`magls`](super::magls)
/// returns, converted to the lane element) into `decoder`: input `n` is bus channel `n`, output `e` ear `e`.
///
/// # Panics
///
/// If `filters` is not `outputs x inputs x len`.
// RULE ZERO: only names `V` and forwards to `MimoUpols::set_ir`.
pub fn set_filters<V: FloatVector, F: FftBackend<V::Element>>(
    decoder: &mut MimoUpols<V, F>,
    buf: &mut [V::Element],
    filters: &[V::Element],
    len: usize,
) {
    use thermite_dsp::node::BlockSliceNode;
    let (i_n, o_n) = (decoder.inputs(), decoder.outputs());
    assert_eq!(filters.len(), i_n * o_n * len, "filters must be outputs x inputs x len");
    for e in 0..o_n {
        for c in 0..i_n {
            decoder.set_ir(buf, e, c, &filters[(e * i_n + c) * len..][..len]);
        }
    }
}

/// A designed binaural decoder: the 2 x `channels` filters (`taps` long each, for one
/// sample rate) that turn an ambisonic bus into headphone signals. The unit to store:
/// design once ([`MagLs::design`](super::MagLs::design)), save [`data`](Self::data) and
/// the three numbers in any format, and rebuild with [`from_parts`](Self::from_parts) at
/// startup instead of designing again. The library reads and writes no files.
///
/// Bilateral filters ([`bilateral`](Self::bilateral), from
/// [`MagLs::bilateral`](super::MagLs::bilateral)) decode a `2 x channels` bus, each ear
/// from its own half. Store the flag with the rest.
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderFilters<E> {
    channels: usize,
    len: usize,
    sample_rate: f64,
    bilateral: bool,
    data: Vec<E>,
}

/// Whether `len` is exactly `2 * channels * taps`, false if that overflows.
fn holds_filters(len: usize, channels: usize, taps: usize) -> bool {
    match channels.checked_mul(2) {
        Some(rows) => match rows.checked_mul(taps) {
            Some(total) => len == total,
            None => false,
        },
        None => false,
    }
}

impl<E: Copy> DecoderFilters<E> {
    /// Filters from their parts, as saved: `data` is `[ear][channel][tap]` (left ear
    /// first). `None` unless `data` holds exactly `2 x channels x taps` samples of
    /// nonzero counts and the sample rate is positive. Head-centred, see
    /// [`with_bilateral`](Self::with_bilateral).
    pub fn from_parts(channels: usize, taps: usize, sample_rate: f64, data: Vec<E>) -> Option<Self> {
        let ok = channels > 0 && taps > 0 && sample_rate > 0.0 && holds_filters(data.len(), channels, taps);
        ok.then_some(Self { channels, len: taps, sample_rate, bilateral: false, data })
    }

    /// The same filters, marked as decoding a bilateral bus (or not).
    #[inline(always)]
    pub fn with_bilateral(mut self, bilateral: bool) -> Self {
        self.bilateral = bilateral;
        self
    }

    /// Whether these filters decode a bilateral bus: ear `e` from bus channels `e
    /// channels..(e + 1) channels`.
    #[inline(always)]
    pub fn bilateral(&self) -> bool {
        self.bilateral
    }

    /// Bus channels the decoder reads: `channels`, or twice that when bilateral.
    #[inline(always)]
    pub fn bus_channels(&self) -> usize {
        if self.bilateral { 2 * self.channels } else { self.channels }
    }

    /// Bus channels (16 at order 3).
    #[inline(always)]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The ambisonic order, when the channel count is a full `(order + 1)^2`.
    pub fn order(&self) -> Option<usize> {
        let root = (self.channels as f64).scalar_sqrt().round() as usize;
        (root * root == self.channels).then(|| root - 1)
    }

    /// Taps per filter.
    #[inline(always)]
    pub fn taps(&self) -> usize {
        self.len
    }

    /// The sample rate (Hz) the filters were designed for. They are wrong at any other.
    #[inline(always)]
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// All samples, `[ear][channel][tap]`.
    #[inline(always)]
    pub fn data(&self) -> &[E] {
        &self.data
    }

    /// The samples, by value.
    #[inline(always)]
    pub fn into_data(self) -> Vec<E> {
        self.data
    }

    /// One ear's filters (`0` left, `1` right), `[channel][tap]`.
    #[inline(always)]
    pub fn ear(&self, ear: usize) -> &[E] {
        &self.data[ear * self.channels * self.len..][..self.channels * self.len]
    }

    /// The filter from bus channel `channel` to `ear`.
    #[inline(always)]
    pub fn filter(&self, ear: usize, channel: usize) -> &[E] {
        &self.data[(ear * self.channels + channel) * self.len..][..self.len]
    }

    /// Loads every filter into `decoder` ([`bus_channels`](Self::bus_channels) inputs, 2
    /// outputs, at least [`taps`](Self::taps) long, such as a [`MimoUpols`] or any
    /// other [`FilterMatrix`]), as [`set_filters`]. Bilateral filters connect each ear to its
    /// own half of the bus only.
    ///
    /// # Panics
    ///
    /// If the decoder's inputs or outputs do not match.
    // RULE ZERO: only names `V` and forwards to `FilterMatrix::set_ir`.
    pub fn load_into<V: FloatVector<Element = E>, D: FilterMatrix<V>>(&self, decoder: &mut D, buf: &mut [E]) {
        let n = self.channels;
        if !self.bilateral {
            assert!(decoder.inputs() == n && decoder.outputs() == 2, "a decoder takes channels inputs and 2 outputs");
            for e in 0..2 {
                for c in 0..n {
                    decoder.set_ir(buf, e, c, self.filter(e, c));
                }
            }
            return;
        }
        assert!(decoder.inputs() == 2 * n && decoder.outputs() == 2, "a bilateral decoder takes 2 x channels inputs and 2 outputs");
        for e in 0..2 {
            for c in 0..n {
                decoder.set_ir(buf, e, e * n + c, self.filter(e, c));
            }
        }
    }

    /// Loads the left ear's filters into a [`MidSideDecoder`], only for symmetric,
    /// head-centred filters ([`DecoderFilters::symmetry_error`] near zero).
    ///
    /// # Panics
    ///
    /// If the filters are bilateral.
    // RULE ZERO: only names `V` and forwards to `MidSideDecoder::set_filters`.
    pub fn load_into_mid_side<V: FloatVector<Element = E>, F: FftBackend<E>>(&self, decoder: &mut MidSideDecoder<V, F>, buf: &mut [E]) {
        assert!(!self.bilateral, "mid/side decoding needs one head-centred bus");
        decoder.set_filters(buf, self.ear(0), self.len);
    }
}

impl DecoderFilters<f64> {
    /// The filters rounded to `f32`, the usual playback precision (half the storage).
    pub fn to_f32(&self) -> DecoderFilters<f32> {
        DecoderFilters {
            channels: self.channels,
            len: self.len,
            sample_rate: self.sample_rate,
            bilateral: self.bilateral,
            data: self.data.iter().map(|&v| v as f32).collect(),
        }
    }

    /// [`symmetry_error`] of these filters.
    pub fn symmetry_error(&self) -> f64 {
        symmetry_error(&self.data, self.channels, self.len)
    }
}

/// Whether ACN channel `n` is odd under the left-right mirror `y -> -y` (its order `m`
/// is negative: the `sin(m phi)` harmonics).
#[inline(always)]
pub fn mirror_odd(n: usize) -> bool {
    let l = (n as f64).scalar_sqrt() as usize;
    n < l * (l + 1)
}

/// How far `filters` (`[ear][channel][tap]`, `n` channels of `len` taps, as [`magls`](super::magls)
/// returns) are from left-right symmetric: `max |right_c - s_c left_c| / max |left|`
/// with `s_c = -1` on mirror-odd channels ([`mirror_odd`]). Near rounding level for a
/// symmetric HRIR set on a mirror-symmetric grid (MIT KEMAR), so [`MidSideDecoder`] can
/// replace the full 2-ear filter matrix.
pub fn symmetry_error(filters: &[f64], n: usize, len: usize) -> f64 {
    assert_eq!(filters.len(), 2 * n * len, "filters must be 2 x n x len");
    let (left, right) = filters.split_at(n * len);
    let scale = left.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut worst = 0.0f64;
    for c in 0..n {
        let s = if mirror_odd(c) { -1.0 } else { 1.0 };
        for t in 0..len {
            worst = worst.max((right[c * len + t] - s * left[c * len + t]).abs());
        }
    }
    if scale > 0.0 { worst / scale } else { 0.0 }
}

/// A binaural decoder for left-right symmetric filters: each bus channel goes through one
/// filter (the left ear's) instead of two. With `M` the mirror-even channels' filtered
/// sum and `S` the mirror-odd channels', left = `M + S` and right = `M - S` (the right
/// ear's filter is the left's with the mirror-odd channels negated), so the per-block
/// multiply-accumulate halves. The forward transforms (one per channel) and inverse
/// transforms (two) are unchanged. Resonance Audio and the IEM BinauralDecoder use the
/// same split.
///
/// A [`BlockSliceNode`](thermite_dsp::node::BlockSliceNode) of `[T][n]` bus frames in, `[T][2]`
/// out. Use it only when [`symmetry_error`] is near zero.
pub struct MidSideDecoder<V, F> {
    mid: MimoUpols<V, F>,
    side: MimoUpols<V, F>,
    n: usize,
    /// Mirror-even then mirror-odd channel indices.
    even: Vec<usize>,
    odd: Vec<usize>,
}

// RULE ZERO: construction and filter loading. Only names `V` and forwards to the two
// `MimoUpols`.
impl<V: FloatVector, F: FftBackend<V::Element>> MidSideDecoder<V, F> {
    /// A decoder for `n` bus channels (ACN), block `block`, filters up to `len` taps.
    /// `fft()` makes one transform of length `2 block` (called twice).
    pub fn new(n: usize, block: usize, len: usize, mut fft: impl FnMut() -> F) -> Self {
        let even: Vec<usize> = (0..n).filter(|&c| !mirror_odd(c)).collect();
        let odd: Vec<usize> = (0..n).filter(|&c| mirror_odd(c)).collect();
        let mid = MimoUpols::new(fft(), block, len, even.len(), 1);
        let side = MimoUpols::new(fft(), block, len, odd.len().max(1), 1);
        Self {
            mid,
            side,
            n,
            even,
            odd,
        }
    }

    /// Loads the left ear's filters (`[channel][tap]`, `len` taps each, the first half of
    /// what [`magls`](super::magls) returns, converted to the lane element).
    ///
    /// # Panics
    ///
    /// If `left` is not `n x len`.
    pub fn set_filters(&mut self, buf: &mut [V::Element], left: &[V::Element], len: usize) {
        use thermite_dsp::node::BlockSliceNode;
        assert_eq!(left.len(), self.n * len, "left filters must be n x len");
        let (mbuf, sbuf) = buf.split_at_mut(self.mid.buffer_len());
        for (i, &c) in self.even.iter().enumerate() {
            self.mid.set_ir(mbuf, 0, i, &left[c * len..][..len]);
        }
        for (i, &c) in self.odd.iter().enumerate() {
            self.side.set_ir(sbuf, 0, i, &left[c * len..][..len]);
        }
    }
}

#[cfg(feature = "realfft")]
// RULE ZERO: construction. Only names `V`.
impl<V: FloatVector> MidSideDecoder<V, thermite_dsp::conv::RealFft<V::Element>>
where
    V::Element: realfft::FftNum,
{
    /// [`new`](Self::new) with its transforms planned here: [`RealFft`](thermite_dsp::conv::RealFft)s
    /// of length `2 * block`.
    pub fn with_real_fft(n: usize, block: usize, len: usize) -> Self {
        Self::new(n, block, len, || thermite_dsp::conv::RealFft::new(2 * block))
    }
}

// RULE ZERO: `process_p` and `reset` move scalar elements between the bus and the two
// convolvers and forward the vector work to `MimoUpols::{process_p, reset}`, with no vector
// arithmetic of their own.
impl<V: FloatVector, F: FftBackend<V::Element>> thermite_dsp::node::BlockSliceNode<V> for MidSideDecoder<V, F> {
    #[inline(always)]
    fn inputs(&self) -> usize {
        self.n
    }

    #[inline(always)]
    fn outputs(&self) -> usize {
        2
    }

    #[inline(always)]
    fn block(&self) -> usize {
        self.mid.block()
    }

    /// The two convolvers, then staging for the split inputs and the two mono outputs.
    #[inline(always)]
    fn buffer_len(&self) -> usize {
        let b = self.mid.block();
        self.mid.buffer_len() + self.side.buffer_len() + b * (self.even.len() + self.odd.len().max(1)) + 2 * b
    }

    fn process_p<P: thermite::math::policy::Policy>(
        &mut self,
        buf: &mut [V::Element],
        input: &[V::Element],
        output: &mut [V::Element],
    ) {
        let (b, n) = (self.mid.block(), self.n);
        assert_eq!(input.len(), b * n, "input must be one block of frames");
        assert_eq!(output.len(), 2 * b, "output must be one block of stereo frames");
        let (mbuf, rest) = buf.split_at_mut(self.mid.buffer_len());
        let (sbuf, rest) = rest.split_at_mut(self.side.buffer_len());
        let (ein, rest) = rest.split_at_mut(b * self.even.len());
        let (oin, rest) = rest.split_at_mut(b * self.odd.len().max(1));
        let (m, s) = rest[..2 * b].split_at_mut(b);
        let (ne, no) = (self.even.len(), self.odd.len());
        for t in 0..b {
            for (i, &c) in self.even.iter().enumerate() {
                ein[t * ne + i] = input[t * n + c];
            }
            for (i, &c) in self.odd.iter().enumerate() {
                oin[t * no + i] = input[t * n + c];
            }
        }
        self.mid.process_p::<P>(mbuf, ein, m);
        if no > 0 {
            self.side.process_p::<P>(sbuf, oin, s);
        } else {
            s.fill(V::Element::ZERO);
        }
        for t in 0..b {
            output[2 * t] = m[t] + s[t];
            output[2 * t + 1] = m[t] - s[t];
        }
    }

    fn reset(&mut self, buf: &mut [V::Element]) {
        let (mbuf, rest) = buf.split_at_mut(self.mid.buffer_len());
        self.mid.reset(mbuf);
        let len = self.side.buffer_len();
        self.side.reset(&mut rest[..len]);
    }
}
