//! Per-voice motion smoothing between a game's physics updates and the audio blocks.
//!
//! Physics moves sources at its own rate (e.g. 60 Hz) while audio runs blocks of ~128
//! frames (375 per second at 48 kHz). Feeding the newest position to every per-block stage
//! (delay, encoder weights, air filter, gains) makes a staircase: a position changes only
//! every few blocks and each stage ramps to it within one block. Direction and gain turn
//! grainy, and Doppler, the slope of the delay, pulses at the physics rate.
//!
//! [`Smoother`] sits in between. The bridge [`push`](Smoother::push)es timestamped
//! [`Snapshot`]s as they arrive (between blocks). Once per block,
//! [`update`](Smoother::update) returns a [`MotionBlock`] per lane (lanes = voices): where
//! each voice is at the block's end, how many frames consumers should ramp over, and a
//! teleport mask. Each lane picks its own [`MotionMode`]:
//!
//! - [`Interpolate`](MotionMode::Interpolate): renders [`lag`](MotionConfig::lag) samples
//!   behind and interpolates between the bracketing snapshots (linear, or cubic Hermite
//!   when both carry velocities). Exact on straight lines, adds `lag` of latency. If the
//!   render time passes the newest snapshot (a late update) it extrapolates from it.
//! - [`Extrapolate`](MotionMode::Extrapolate): dead reckoning from the newest snapshot's
//!   position and velocity. A new snapshot blends from the path the voice was on (its
//!   tangent at that moment) to the new path over [`correction`](MotionConfig::correction)
//!   samples with a smoothstep weight, so position and velocity stay continuous. No
//!   latency, but overshoots on sharp turns.
//! - [`Hold`](MotionMode::Hold): moves in a straight line from where the voice was to the
//!   newest snapshot, arriving when the next update is expected (its time plus
//!   [`interval`](MotionConfig::interval)). [`ramp`](MotionBlock::ramp) is the frames left.
//!
//! Teleports are judged against the motion, not a fixed distance: a snapshot is a jump
//! when it lands farther from where the previous snapshot predicted (its position plus
//! velocity times the time between them) than [`slack`](MotionConfig::slack) plus
//! [`factor`](MotionConfig::factor) times the predicted travel. A 300 m/s projectile at
//! 60 Hz moves 5 m per update yet never jumps, while a respawn 5 m away does. A jump is not
//! smoothed: the voice moves there at once and [`teleport`](MotionBlock::teleport) is set
//! for that block (for `Interpolate`, the block whose render time crosses it), e.g. for
//! [`Propagation::set_target_with`](super::propagation::Propagation::set_target_with). A
//! lane's first snapshot is a teleport too (a new voice). Without a velocity to predict
//! with (none given, and fewer than two earlier snapshots to difference) a snapshot past
//! `slack` also counts as a jump, the safe side for a delay line. Give fast voices their
//! velocity from the first snapshot.
//!
//! Units: positions in any frame and unit the caller uses (listener-relative or world),
//! velocities in those units per second, times in samples on the smoother's
//! [`clock`](Smoother::clock) (samples passed to `update` so far). Mapping a game clock onto
//! it is the bridge's job. Everything is fixed-size: pushes and updates never allocate.

use thermite::element::FloatElement;
use thermite::prelude::*;

/// How a voice turns snapshots into per-block positions. See the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MotionMode {
    /// Render `lag` behind, between the bracketing snapshots. Smooth, adds latency.
    #[default]
    Interpolate,
    /// Predict forward from the newest snapshot and blend corrections. No latency.
    Extrapolate,
    /// Ramp to the newest snapshot over the update interval.
    Hold,
}

#[thermite::no_panic_all]
impl MotionMode {
    /// Lane code, as stored in [`Smoother`].
    #[inline(always)]
    fn code<E: FloatElement>(self) -> E {
        match self {
            Self::Interpolate => E::ZERO,
            Self::Extrapolate => E::ONE,
            Self::Hold => const { E::ConstInt::<2>::VALUE },
        }
    }
}

/// One physics update for one voice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Snapshot<E> {
    /// When the position was true, samples on the smoother's [`clock`](Smoother::clock).
    pub at: i64,
    /// The voice's position at `at`.
    pub position: [E; 3],
    /// Units per second. `None` estimates it from the previous snapshot.
    pub velocity: Option<[E; 3]>,
}

/// Smoother settings (durations in samples).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionConfig<E> {
    /// Sample rate, for velocities given per second.
    pub rate: E,
    /// Expected time between snapshots: [`Hold`](MotionMode::Hold)'s ramp.
    pub interval: E,
    /// How far [`Interpolate`](MotionMode::Interpolate) renders behind. At most `K - 1`
    /// times the interval for a [`Smoother`] of `K` snapshots: further back than its oldest
    /// snapshot it holds that position, which steps at every update.
    pub lag: E,
    /// [`Extrapolate`](MotionMode::Extrapolate)'s blend time onto a corrected path.
    pub correction: E,
    /// Teleport threshold: deviation from the predicted position allowed on top of
    /// `factor` times the predicted travel (position units).
    pub slack: E,
    /// Teleport threshold: multiple of the predicted travel allowed on top of `slack`.
    pub factor: E,
}

#[thermite::no_panic_all]
impl<E: FloatElement> MotionConfig<E> {
    /// Updates at `update_hz` with sample rate `rate`: interval, lag and correction one
    /// update interval each, `slack` 1 unit (a metre for metre positions), `factor` 1 (a
    /// snapshot may land as far off the prediction as the predicted travel itself, i.e.
    /// stop or reverse, before it counts as a jump).
    #[inline(always)]
    pub fn new(rate: E, update_hz: E) -> Self {
        let interval = rate / update_hz;
        Self {
            rate,
            interval,
            lag: interval,
            correction: interval,
            slack: E::ONE,
            factor: E::ONE,
        }
    }
}

/// One block's motion per lane, from [`Smoother::update`].
#[derive(Debug, Clone, Copy)]
pub struct MotionBlock<V: GenericVector> {
    /// Where each voice is at the block's end: ramp every per-block stage to it over the
    /// block (for `Hold` lanes this is already a step along the longer ramp).
    pub position: [V; 3],
    /// Where the voice is heading: `position`, except on `Hold` lanes, the newest snapshot.
    pub target: [V; 3],
    /// Frames until `target` is reached: the block length, or on `Hold` lanes the frames
    /// left until the next expected update (at least the block length). A stage that
    /// keeps its own ramp state can head for `target` over `ramp` frames instead of using
    /// `position` (e.g. a delay ramped linearly in delay, a constant pitch).
    pub ramp: V,
    /// Lanes whose voice jumped this block (or is new): cut or crossfade, do not glide.
    pub teleport: V::Mask,
}

#[thermite::no_panic_all]
impl<V: FloatVector> MotionBlock<V> {
    /// The share of the way from the current value to the value at `target` that a stage
    /// covers in this block of `frames`: `frames / ramp`, 1 where the ramp ends here.
    #[inline(always)]
    pub fn fraction(&self, frames: usize) -> V {
        let n = V::splat(<V::Element as FloatElement>::from_int(frames as thermite::LargeInt));
        let f = n / self.ramp.max(n);
        self.ramp.cmp_gt(n).select(f, V::ONE)
    }
}

/// Motion smoother, one voice per lane, each with its own [`MotionMode`], keeping the `K`
/// (at least 2) most recent snapshots per lane. See the module docs.
///
/// The mode is per lane, not per smoother, because voices of every kind share lane groups
/// (a `pool::VoicePool` spawns a projectile next to an ambience): every
/// mode is evaluated each block and selected per lane, a block-rate cost.
///
/// Per block: [`push`](Self::push) whatever snapshots arrived, then
/// [`update`](Self::update) once with the block's length. New voice in a lane:
/// [`reset_lane`](Self::reset_lane) (its next snapshot is then a teleport).
#[derive(Debug, Clone, Copy)]
pub struct Smoother<V, const K: usize = 4> {
    /// Snapshot `k` per lane, newest at 0. Times are relative to the current block's
    /// start. Velocities are per sample.
    t: [V; K],
    p: [[V; 3]; K],
    v: [[V; 3]; K],
    /// 1 where the velocity was given.
    given: [V; K],
    /// Where snapshot `k` jumped from snapshot `k + 1`: 2 judged against a known velocity,
    /// 1 unjudged (no velocity yet), else 0.
    jump: [V; K],
    /// Snapshots held, up to `K`, 0 until a lane's first.
    count: V,
    /// 1 on lanes with a new voice or a jump since the last update.
    born: V,
    jumped: V,
    /// 1 on lanes with a snapshot since the last update.
    fresh: V,
    /// [`MotionMode`] codes.
    mode: V,
    /// Extrapolation's blend: the old path's position and velocity at the switch, and
    /// samples since the switch at the block start (held at `correction`).
    anchor: [V; 3],
    anchor_v: [V; 3],
    since: V,
    /// Output at the last block's end and its velocity (per sample).
    last: [V; 3],
    last_v: [V; 3],
    clock: i64,
    inv_rate: V,
    interval: V,
    lag: V,
    correction: V,
    slack: V,
    factor: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector, const K: usize> Smoother<V, K> {
    /// Every lane empty (no snapshot yet) in mode `mode`.
    ///
    /// # Panics
    ///
    /// If `K < 2`.
    #[inline(always)]
    #[may_panic]
    pub fn new(cfg: MotionConfig<V::Element>, mode: MotionMode) -> Self {
        assert!(K >= 2, "the ring needs two snapshots");
        let z = [V::ZERO; 3];
        let mut s = Self {
            t: [V::ZERO; K],
            p: [z; K],
            v: [z; K],
            given: [V::ZERO; K],
            jump: [V::ZERO; K],
            count: V::ZERO,
            born: V::ZERO,
            jumped: V::ZERO,
            fresh: V::ZERO,
            mode: V::splat(mode.code()),
            anchor: z,
            anchor_v: z,
            since: V::ZERO,
            last: z,
            last_v: z,
            clock: 0,
            inv_rate: V::ZERO,
            interval: V::ZERO,
            lag: V::ZERO,
            correction: V::ZERO,
            slack: V::ZERO,
            factor: V::ZERO,
        };
        s.configure(cfg);
        s.since = s.correction;
        s
    }

    /// Replaces the settings (all lanes).
    #[inline(always)]
    pub fn configure(&mut self, cfg: MotionConfig<V::Element>) {
        self.inv_rate = V::splat(V::Element::ONE / cfg.rate);
        self.interval = V::splat(cfg.interval);
        self.lag = V::splat(cfg.lag);
        // At least a sample, so the blend weight stays finite.
        self.correction = V::splat(cfg.correction).max(V::ONE);
        self.slack = V::splat(cfg.slack);
        self.factor = V::splat(cfg.factor);
    }

    /// Samples passed to [`update`](Self::update) so far: the time of the next block's
    /// start, the clock [`Snapshot::at`] is on.
    #[inline(always)]
    pub fn clock(&self) -> i64 {
        self.clock
    }

    /// Moves the clock (e.g. to align it with a stream position) without moving any
    /// stored snapshot in time.
    #[inline(always)]
    pub fn set_clock(&mut self, clock: i64) {
        self.clock = clock;
    }

    /// Lane `lane`'s mode.
    ///
    /// # Panics
    ///
    /// If `lane` is out of range.
    #[inline(always)]
    #[may_panic]
    pub fn mode(&self, lane: usize) -> MotionMode {
        let c = self.mode.extractv(lane);
        if c == MotionMode::Interpolate.code() {
            MotionMode::Interpolate
        } else if c == MotionMode::Extrapolate.code() {
            MotionMode::Extrapolate
        } else {
            MotionMode::Hold
        }
    }

    /// Sets lane `lane`'s mode, which applies from the next update.
    ///
    /// # Panics
    ///
    /// If `lane` is out of range.
    #[inline(always)]
    #[may_panic]
    pub fn set_mode(&mut self, lane: usize, mode: MotionMode) {
        self.mode = self.mode.insertv(lane, mode.code());
    }

    /// Forgets lane `lane`'s snapshots: its next snapshot starts a new voice.
    ///
    /// # Panics
    ///
    /// If `lane` is out of range.
    #[inline(always)]
    #[may_panic]
    pub fn reset_lane(&mut self, lane: usize) {
        let z = V::Element::ZERO;
        self.count = self.count.insertv(lane, z);
        self.fresh = self.fresh.insertv(lane, z);
        self.born = self.born.insertv(lane, z);
        self.jumped = self.jumped.insertv(lane, z);
    }

    /// Records a snapshot for lane `lane`. Snapshots must come in time order: one not
    /// newer than the lane's newest is ignored (returns `false`).
    ///
    /// # Panics
    ///
    /// If `lane` is out of range.
    #[inline(always)]
    #[may_panic]
    pub fn push(&mut self, lane: usize, s: Snapshot<V::Element>) -> bool {
        assert!(lane < V::LANES, "lane out of range");
        let (zero, one) = (V::Element::ZERO, V::Element::ONE);
        // Relative to the block start, clamped inside f32's exact integers.
        let rel = (s.at - self.clock).clamp(-(1 << 23), 1 << 23);
        let at = V::Element::from_int(rel as thermite::LargeInt);
        let held = self.count.extractv(lane);
        let first = held == zero;
        if !first && at <= self.t[0].extractv(lane) {
            return false;
        }
        let inv_rate = self.inv_rate.extractv(0);
        let mut vel = s.velocity.unwrap_or([zero; 3]);
        for c in &mut vel {
            *c = *c * inv_rate;
        }
        let given = if s.velocity.is_some() { one } else { zero };
        if first {
            for k in 0..K {
                self.write(k, lane, at, s.position, vel, given, zero);
            }
            self.born = self.born.insertv(lane, one);
        } else {
            // Shift this lane's ring by one.
            for k in (1..K).rev() {
                let (p, v) = (lane3(&self.p[k - 1], lane), lane3(&self.v[k - 1], lane));
                let (t, g, j) = (
                    self.t[k - 1].extractv(lane),
                    self.given[k - 1].extractv(lane),
                    self.jump[k - 1].extractv(lane),
                );
                self.write(k, lane, t, p, v, g, j);
            }
            // Where the previous snapshot predicted this one, and how far it travelled.
            let p1 = lane3(&self.p[1], lane);
            let (v1, known) = self.velocity_at(lane, held);
            let dt = at - self.t[1].extractv(lane);
            let (mut dev, mut speed) = (zero, zero);
            for c in 0..3 {
                let d = s.position[c] - v1[c].mul_adde(dt, p1[c]);
                dev = d.mul_adde(d, dev);
                speed = v1[c].mul_adde(v1[c], speed);
            }
            let speed = V::splat(speed).sqrt().extractv(0);
            // |dev| > slack + factor |v1| dt, squared. Without a velocity to predict with
            // the jump is unjudged (1): still a teleport, but the pair stays usable for
            // differencing, so a fast voice is not flagged again at its next snapshot.
            let allowed = (self.factor.extractv(0) * dt).mul_adde(speed, self.slack.extractv(0));
            let known = known || self.given[1].extractv(lane) != zero;
            let jump = if dev <= allowed * allowed {
                zero
            } else if known {
                const { <V::Element as FloatElement>::ConstInt::<2>::VALUE }
            } else {
                one
            };
            if jump != zero {
                self.jumped = self.jumped.insertv(lane, one);
            }
            self.write(0, lane, at, s.position, vel, given, jump);
        }
        let k = V::Element::from_int(K as thermite::LargeInt);
        let n = held + one;
        self.count = self.count.insertv(lane, if n > k { k } else { n });
        self.fresh = self.fresh.insertv(lane, one);
        true
    }

    /// Snapshot 1's velocity on lane `lane` (after the shift) and whether it is known:
    /// given, else differenced from snapshot 2 when the lane held two before this push and
    /// no judged jump separates them, else unknown (zero).
    #[inline(always)]
    fn velocity_at(&self, lane: usize, held: V::Element) -> ([V::Element; 3], bool) {
        let z = V::Element::ZERO;
        if self.given[1].extractv(lane) != z {
            return (lane3(&self.v[1], lane), true);
        }
        if K < 3
            || held < const { <V::Element as FloatElement>::ConstInt::<2>::VALUE }
            || self.jump[1].extractv(lane) > V::Element::ONE
        {
            return ([z; 3], false);
        }
        let dt = self.t[1].extractv(lane) - self.t[2].extractv(lane);
        let (p1, p2) = (lane3(&self.p[1], lane), lane3(&self.p[2], lane));
        let mut v = [z; 3];
        for c in 0..3 {
            v[c] = (p1[c] - p2[c]) / dt;
        }
        (v, true)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn write(
        &mut self,
        k: usize,
        lane: usize,
        t: V::Element,
        p: [V::Element; 3],
        v: [V::Element; 3],
        given: V::Element,
        jump: V::Element,
    ) {
        self.t[k] = self.t[k].insertv(lane, t);
        for c in 0..3 {
            self.p[k][c] = self.p[k][c].insertv(lane, p[c]);
            self.v[k][c] = self.v[k][c].insertv(lane, v[c]);
        }
        self.given[k] = self.given[k].insertv(lane, given);
        self.jump[k] = self.jump[k].insertv(lane, jump);
    }

    /// The motion for the block of `frames` samples starting now, then advances the
    /// clock by `frames`. Lanes without a snapshot report the origin.
    #[inline(always)]
    pub fn update(&mut self, frames: usize) -> MotionBlock<V> {
        let n = V::splat(<V::Element as FloatElement>::from_int(frames as thermite::LargeInt));
        let (zero, one) = (V::ZERO, V::ONE);
        let two: V = thermite::const_splat!(int <V::Element>: 2);
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        let born = self.born.cmp_gt(zero);
        let fresh = self.fresh.cmp_gt(zero);
        let jumped = self.jumped.cmp_gt(zero) | born;

        // Snapshot 0's velocity: given, else differenced (none across a judged jump or
        // with one snapshot).
        let dt01 = self.t[0] - self.t[1];
        let can_diff = self.count.cmp_ge(two) & !self.jump[0].cmp_gt(one) & dt01.cmp_gt(zero);
        let inv01 = one / can_diff.select(dt01, one);
        let given0 = self.given[0].cmp_gt(zero);
        let mut vel0 = [zero; 3];
        for c in 0..3 {
            let diff = can_diff.select((self.p[0][c] - self.p[1][c]) * inv01, zero);
            vel0[c] = given0.select(self.v[0][c], diff);
        }

        // Extrapolate: a fresh snapshot starts a blend from the current path's tangent. A
        // jump skips it.
        for c in 0..3 {
            self.anchor[c] = fresh.select(self.last[c], self.anchor[c]);
            self.anchor_v[c] = fresh.select(self.last_v[c], self.anchor_v[c]);
        }
        self.since = jumped.select(self.correction, fresh.select(V::ZERO, self.since));
        let u = self.since + n;
        let inv_c = one / self.correction;
        let s = (u * inv_c).min(one);
        // w = 1 - s^2 (3 - 2 s), w' = -6 s (1 - s) / correction.
        let w = (s * s).nmul_adde(two.nmul_adde(s, three), one);
        let dw = (s * thermite::const_splat!(int <V::Element>: -6) * (one - s)) * inv_c;
        let dt0 = n - self.t[0];
        let mut ext = [V::ZERO; 3];
        let mut ext_v = [V::ZERO; 3];
        for c in 0..3 {
            let new = vel0[c].mul_adde(dt0, self.p[0][c]);
            let old = self.anchor_v[c].mul_adde(u, self.anchor[c]);
            ext[c] = (old - new).mul_adde(w, new);
            ext_v[c] = (old - new).mul_adde(dw, (self.anchor_v[c] - vel0[c]).mul_adde(w, vel0[c]));
        }

        // Hold: a straight line from the last output to snapshot 0, arriving one interval
        // after it.
        let remaining = (self.t[0] + self.interval).max(n);
        let arrive = remaining.cmp_le(n) | jumped;
        let f = n / remaining;
        let mut hold = [zero; 3];
        for c in 0..3 {
            hold[c] = arrive.select(self.p[0][c], (self.p[0][c] - self.last[c]).mul_adde(f, self.last[c]));
        }

        // Interpolate at `tr`: the pair (k, k + 1) with t[k + 1] <= tr, smallest k.
        let tr = n - self.lag;
        let mut hi = K - 2;
        let (mut ht, mut lt) = (self.t[hi], self.t[hi + 1]);
        let (mut hp, mut lp) = (self.p[hi], self.p[hi + 1]);
        let (mut hv, mut lv) = (self.v[hi], self.v[hi + 1]);
        let (mut hg, mut lg) = (self.given[hi], self.given[hi + 1]);
        let mut hj = self.jump[hi];
        while hi > 0 {
            hi -= 1;
            let m = self.t[hi + 1].cmp_le(tr);
            ht = m.select(self.t[hi], ht);
            lt = m.select(self.t[hi + 1], lt);
            hg = m.select(self.given[hi], hg);
            lg = m.select(self.given[hi + 1], lg);
            hj = m.select(self.jump[hi], hj);
            for c in 0..3 {
                hp[c] = m.select(self.p[hi][c], hp[c]);
                lp[c] = m.select(self.p[hi + 1][c], lp[c]);
                hv[c] = m.select(self.v[hi][c], hv[c]);
                lv[c] = m.select(self.v[hi + 1][c], lv[c]);
            }
        }
        let span = ht - lt;
        let wide = span.cmp_gt(V::ZERO);
        let x = ((tr - lt) / wide.select(span, one)).max(V::ZERO).min(one);
        let x = wide.select(x, tr.cmp_ge(ht).select(one, V::ZERO));
        // Hermite basis: h00 = (1 + 2x)(1 - x)^2, h10 = x (1 - x)^2, h01 = x^2 (3 - 2x),
        // h11 = x^2 (x - 1).
        let x1 = one - x;
        let h10 = x * x1 * x1;
        let h01 = x * x * two.nmul_adde(x, three);
        let h00 = one - h01;
        let h11 = x * x * (x - one);
        let hermite = hg.cmp_gt(zero) & lg.cmp_gt(zero);
        let step = hj.cmp_gt(zero);
        let past = tr.cmp_gt(self.t[0]);
        let ahead = tr - self.t[0];
        // Across a jump: the older snapshot (moving on with its velocity, if given) until
        // the render time reaches the newer one.
        let before = lg.cmp_gt(zero).select(tr - lt, zero);
        let mut interp = [V::ZERO; 3];
        for c in 0..3 {
            let line = (hp[c] - lp[c]).mul_adde(x, lp[c]);
            let cubic = h00 * lp[c] + h01 * hp[c] + (h10 * lv[c] + h11 * hv[c]) * span;
            let y = hermite.select(cubic, line);
            let y = step.select(x.cmp_ge(one).select(hp[c], lv[c].mul_adde(before, lp[c])), y);
            interp[c] = past.select(vel0[c].mul_adde(ahead, self.p[0][c]), y);
        }
        // A jump the render time crosses in this block, or crossed before it arrived.
        let prev = tr - n;
        let mut crossed = jumped & self.t[0].cmp_le(prev);
        for k in 0..K {
            crossed |= self.jump[k].cmp_gt(zero) & self.t[k].cmp_gt(prev) & self.t[k].cmp_le(tr);
        }

        // Per lane, by mode (codes 0, 1, 2).
        let interp_m = self.mode.cmp_lt(one);
        let hold_m = self.mode.cmp_gt(one);
        let ext_m = self.mode.cmp_eq(one);
        let teleport = born | (interp_m & crossed) | (!interp_m & jumped);
        let inv_n = one / n;
        let mut position = [V::ZERO; 3];
        let mut target = [V::ZERO; 3];
        for c in 0..3 {
            let pos = interp_m.select(interp[c], hold_m.select(hold[c], ext[c]));
            position[c] = pos;
            target[c] = hold_m.select(self.p[0][c], pos);
            // An empty block has no velocity of its own.
            let moved = if frames == 0 {
                self.last_v[c]
            } else {
                (pos - self.last[c]) * inv_n
            };
            let moved = teleport.select(vel0[c], moved);
            self.last_v[c] = ext_m.select(ext_v[c], moved);
            self.last[c] = pos;
        }
        let ramp = (hold_m & !teleport).select(remaining, n);
        let empty = self.count.cmp_eq(V::ZERO);

        // Advance to the next block.
        for k in 0..K {
            self.t[k] -= n;
        }
        self.since = (self.since + n).min(self.correction);
        self.born = V::ZERO;
        self.jumped = V::ZERO;
        self.fresh = V::ZERO;
        self.clock += frames as i64;
        for c in 0..3 {
            position[c] = position[c].nz(empty);
            target[c] = target[c].nz(empty);
        }
        MotionBlock {
            position,
            target,
            ramp,
            teleport: teleport & !empty,
        }
    }
}

/// Lane `lane` of a 3-vector.
#[inline(always)]
#[thermite::no_panic]
fn lane3<V: FloatVector>(v: &[V; 3], lane: usize) -> [V::Element; 3] {
    let mut o = [V::Element::ZERO; 3];
    for c in 0..3 {
        o[c] = v[c].extractv(lane);
    }
    o
}
