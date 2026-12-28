//! MIDI Polyphonic Expression (MPE) zone state: per-note pitch bend, pressure and timbre.
//!
//! In MPE (MIDI Manufacturers Association, "MIDI Polyphonic Expression", v1.0, 2018)
//! each sounding note gets its own member channel, so channel-wide messages on that
//! channel (pitch bend, channel pressure, CC 74) shape that note alone. The zone's
//! master channel carries messages for every note. Default pitch-bend ranges are 48
//! semitones on member channels and 2 on the master. This is control-rate bookkeeping:
//! feed it decoded messages, then read each voice's expression into its lane at block
//! rate.

/// Expression of one channel, as the latest messages left it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelExpression {
    /// Pitch bend in semitones (bend value scaled by the channel's range).
    pub bend: f32,
    /// Channel pressure, 0...1.
    pub pressure: f32,
    /// Timbre (CC 74), 0...1, centered at 1/2 (64) until set.
    pub timbre: f32,
    /// Pitch-bend range, semitones.
    pub bend_range: f32,
}

impl ChannelExpression {
    const fn new(bend_range: f32) -> Self {
        Self {
            bend: 0.0,
            pressure: 0.0,
            timbre: 0.5,
            bend_range,
        }
    }
}

/// One MPE zone: a master channel and member channels `first..=last` (channel numbers
/// 0...15).
#[derive(Debug, Clone, PartialEq)]
pub struct MpeZone {
    /// The master channel (0 for a lower zone, 15 for an upper zone).
    pub master: u8,
    /// First member channel.
    pub first: u8,
    /// Last member channel.
    pub last: u8,
    channels: [ChannelExpression; 16],
}

#[thermite::no_panic_all]
impl MpeZone {
    /// A lower zone: master channel 0, `members` member channels starting at 1.
    pub fn lower(members: u8) -> Self {
        Self::build(0, 1, members.clamp(1, 15))
    }

    /// An upper zone: master channel 15, `members` member channels counting down from 14.
    pub fn upper(members: u8) -> Self {
        let m = members.clamp(1, 15);
        Self::build(15, 15 - m, 14)
    }

    fn build(master: u8, first: u8, last: u8) -> Self {
        let mut channels = [ChannelExpression::new(48.0); 16];
        channels[master as usize].bend_range = 2.0;
        Self {
            master,
            first,
            last,
            channels,
        }
    }

    /// Whether `channel` is one of the zone's member channels.
    pub fn is_member(&self, channel: u8) -> bool {
        (self.first..=self.last).contains(&channel)
    }

    /// A pitch-bend message: `value` is the 14-bit bend (0...16383, center 8192).
    pub fn pitch_bend(&mut self, channel: u8, value: u16) {
        let c = &mut self.channels[(channel & 15) as usize];
        c.bend = (value.min(16383) as f32 - 8192.0) / 8192.0 * c.bend_range;
    }

    /// A channel-pressure message (0...127).
    pub fn pressure(&mut self, channel: u8, value: u8) {
        self.channels[(channel & 15) as usize].pressure = value.min(127) as f32 / 127.0;
    }

    /// A CC 74 (timbre) message (0...127).
    pub fn timbre(&mut self, channel: u8, value: u8) {
        self.channels[(channel & 15) as usize].timbre = value.min(127) as f32 / 127.0;
    }

    /// Sets a channel's pitch-bend range (RPN 0), semitones.
    pub fn set_bend_range(&mut self, channel: u8, semitones: f32) {
        self.channels[(channel & 15) as usize].bend_range = semitones;
    }

    /// Resets a member channel's bend, pressure and timbre to their defaults.
    ///
    /// MPE senders set a note's initial bend, pressure and timbre just before its note-on
    /// message, so call this when a channel is freed (after the note-off), not at the
    /// note-on, where it would discard them.
    pub fn reset_channel(&mut self, channel: u8) {
        let c = &mut self.channels[(channel & 15) as usize];
        (c.bend, c.pressure, c.timbre) = (0.0, 0.0, 0.5);
    }

    /// A channel's expression.
    pub fn channel(&self, channel: u8) -> &ChannelExpression {
        &self.channels[(channel & 15) as usize]
    }

    /// The pitch (in MIDI key units, fractional) of `key` playing on `channel`: the key
    /// plus the member channel's bend plus the master channel's.
    pub fn pitch(&self, key: u8, channel: u8) -> f32 {
        key as f32 + self.channel(channel).bend + self.channel(self.master).bend
    }
}
