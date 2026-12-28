//! Voice slots for lane-parallel synthesis: which lanes of which vectors hold a live
//! voice.
//!
//! Voices live in SoA state arrays, one vector ("group") of `LANES` voices per entry,
//! as every node in this crate runs them. A [`VoicePool`] does the bookkeeping:
//! [`spawn`](VoicePool::spawn) hands out the lowest free slot, so live voices pack
//! into the lowest groups. [`retire`](VoicePool::retire) frees lanes (from a finished
//! mask, as bits), [`groups_in_use`](VoicePool::groups_in_use) is how many groups the
//! render loop must run, and [`compact`](VoicePool::compact) moves the highest live
//! voices into holes, listing the moves so each state array can follow them with
//! [`move_lane`]. Spawns and retires happen at block rate, so this is scalar.
//!
//! A typical block: retire voices whose envelope finished, spawn new events into free
//! slots (initializing their lanes), compact when holes waste whole groups, then
//! render groups `0..groups_in_use()`.

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

/// Group (vector index) and lane of one voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Slot {
    /// Index of the vector in the state arrays.
    pub group: usize,
    /// Lane within that vector.
    pub lane: usize,
}

/// Occupancy of `groups` vectors of `lanes` voices each (one bit per lane, lane 0 the
/// lowest bit, up to 64 lanes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoicePool {
    lanes: usize,
    occupied: Vec<u64>,
    live: usize,
    /// Spawn order per slot (`group * lanes + lane`), for stealing the oldest.
    stamps: Vec<u64>,
    clock: u64,
}

/// Which live voice [`VoicePool::spawn_or_steal`] takes when the pool is full.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Steal {
    /// The voice spawned longest ago.
    Oldest,
    /// The voice spawned most recently.
    Newest,
    /// The voice with the lowest level (ties: the oldest).
    Quietest,
}

#[thermite::no_panic_all]
impl VoicePool {
    /// An empty pool of `groups` groups of `lanes` lanes.
    ///
    /// # Panics
    ///
    /// If `lanes` is 0 or more than 64.
    #[may_panic]
    pub fn new(groups: usize, lanes: usize) -> Self {
        assert!((1..=64).contains(&lanes), "1 to 64 lanes");
        Self {
            lanes,
            occupied: vec![0; groups],
            live: 0,
            stamps: vec![0; groups * lanes],
            clock: 0,
        }
    }

    /// Index of `slot` in per-slot arrays (`group * lanes + lane`).
    #[inline(always)]
    pub fn index(&self, slot: Slot) -> usize {
        slot.group * self.lanes + slot.lane
    }

    /// Marks `slot` as spawned now.
    #[inline(always)]
    fn stamp(&mut self, slot: Slot) {
        self.clock += 1;
        // Callers pass occupied slots, all below `capacity() == stamps.len()`.
        let i = self.index(slot);
        if let Some(s) = self.stamps.get_mut(i) {
            *s = self.clock;
        }
    }

    /// Takes the lowest free slot or, when full, steals a live voice by `policy`. The
    /// flag says whether it was stolen (the caller should fade or reset that voice).
    /// `levels` gives each slot's current level (indexed by [`index`](Self::index)) and
    /// is read only for [`Steal::Quietest`]. `None` only for a pool of no slots.
    ///
    /// # Panics
    ///
    /// For [`Steal::Quietest`], if `levels` is shorter than the capacity.
    #[may_panic]
    pub fn spawn_or_steal<T: PartialOrd + Copy>(&mut self, policy: Steal, levels: &[T]) -> Option<(Slot, bool)> {
        if let Some(slot) = self.spawn() {
            return Some((slot, false));
        }
        let mut best: Option<(Slot, usize)> = None;
        for group in 0..self.occupied.len() {
            for lane in 0..self.lanes {
                let slot = Slot { group, lane };
                let i = self.index(slot);
                let better = match best {
                    None => true,
                    Some((_, b)) => match policy {
                        Steal::Oldest => self.stamps[i] < self.stamps[b],
                        Steal::Newest => self.stamps[i] > self.stamps[b],
                        Steal::Quietest => match levels[i].partial_cmp(&levels[b]) {
                            Some(core::cmp::Ordering::Less) => true,
                            Some(core::cmp::Ordering::Equal) => self.stamps[i] < self.stamps[b],
                            _ => false,
                        },
                    },
                };
                if better {
                    best = Some((slot, i));
                }
            }
        }
        let (slot, _) = best?;
        self.stamp(slot);
        Some((slot, true))
    }

    /// Bits of every lane of a group.
    #[inline(always)]
    fn full(&self) -> u64 {
        if self.lanes == 64 {
            u64::MAX
        } else {
            (1u64 << self.lanes) - 1
        }
    }

    /// Total slots.
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.occupied.len() * self.lanes
    }

    /// Live voices.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.live
    }

    /// Whether no voice is live.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Live lanes of `group`, as bits.
    #[inline(always)]
    #[may_panic]
    pub fn occupied(&self, group: usize) -> u64 {
        self.occupied[group]
    }

    /// Whether `slot` holds a live voice.
    #[inline(always)]
    #[may_panic]
    pub fn is_live(&self, slot: Slot) -> bool {
        self.occupied[slot.group] >> slot.lane & 1 == 1
    }

    /// One past the highest group with a live voice: render groups `0..` this.
    pub fn groups_in_use(&self) -> usize {
        self.occupied.iter().rposition(|&g| g != 0).map_or(0, |g| g + 1)
    }

    /// Takes the lowest free slot (lowest group, then lowest lane), or `None` when full.
    /// The caller initializes the voice's lanes in its state arrays.
    pub fn spawn(&mut self) -> Option<Slot> {
        let full = self.full();
        let group = self.occupied.iter().position(|&g| !g & full != 0)?;
        let lane = (!self.occupied[group] & full).trailing_zeros() as usize;
        self.occupied[group] |= 1 << lane;
        self.live += 1;
        let slot = Slot { group, lane };
        self.stamp(slot);
        Some(slot)
    }

    /// Frees the lanes of `group` set in `bits` (e.g. a finished-envelope mask's
    /// `native_bitmask`). Lanes already free are ignored.
    #[may_panic]
    pub fn retire(&mut self, group: usize, bits: u64) {
        let gone = self.occupied[group] & bits;
        self.occupied[group] &= !gone;
        self.live -= gone.count_ones() as usize;
    }

    /// Frees one slot.
    #[inline(always)]
    #[may_panic]
    pub fn retire_slot(&mut self, slot: Slot) {
        self.retire(slot.group, 1 << slot.lane);
    }

    /// Packs live voices into the lowest slots: while a free slot lies below a live
    /// one, the highest live voice moves to the lowest free slot. Appends each move
    /// `(from, to)` to `moves`, in order. Apply them to every state array with
    /// [`move_lane`]. Afterwards the live voices occupy exactly the first `len()`
    /// slots in (group, lane) order.
    #[may_panic]
    pub fn compact(&mut self, moves: &mut Vec<(Slot, Slot)>) {
        let lanes = self.lanes;
        let full = self.full();
        loop {
            let Some(hi) = self.occupied.iter().rposition(|&g| g != 0) else {
                return;
            };
            let from = Slot {
                group: hi,
                lane: 63 - self.occupied[hi].leading_zeros() as usize,
            };
            let Some(lo) = self.occupied.iter().position(|&g| !g & full != 0) else {
                return;
            };
            let to = Slot {
                group: lo,
                lane: (!self.occupied[lo] & full).trailing_zeros() as usize,
            };
            if to.group * lanes + to.lane >= from.group * lanes + from.lane {
                return;
            }
            self.occupied[from.group] &= !(1 << from.lane);
            self.occupied[to.group] |= 1 << to.lane;
            let (fi, ti) = (self.index(from), self.index(to));
            self.stamps[ti] = self.stamps[fi];
            moves.push((from, to));
        }
    }
}

/// Copies lane `from` of a voice state array (one vector per group) to lane `to`: the
/// move [`VoicePool::compact`] lists, for one field of the voices' state.
#[inline(always)]
pub fn move_lane<V: GenericVector>(field: &mut [V], from: Slot, to: Slot) {
    let v = field[from.group].extractv(from.lane);
    field[to.group] = field[to.group].insertv(to.lane, v);
}
