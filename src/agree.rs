// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Which channels have been doing the same thing to their voices, and since when: \[1\]

use crate::driver::{RPN_NONE, SOUND_CC_SHIFT};
use crate::midi::{Event, CHANNELS};

/// A channel's controllers, as `Driver` keeps them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Controls {
    pub bend: i16,
    pub bend_range: f64,
    pub coarse_tune: f64,
    pub fine_tune_raw: u16,
    pub rpn: u16,
    /// Volume, expression and pan, each with its fine half after it, and the soft \[2\]
    pub gain: [u8; 7],
    /// CC71 to CC75.
    pub sound: [u8; 5],
    /// Modulation, its fine half, and tremolo.
    pub lfo: [u8; 3],
}

impl Controls {
    pub fn power_on() -> Self {
        Controls {
            bend: 0,
            bend_range: 2.0,
            coarse_tune: 0.0,
            fine_tune_raw: 8192,
            rpn: 0,
            gain: [crate::bank::POWER_ON_VOLUME, 0, 127, 0, 64, 0, 0],
            sound: [64; 5],
            lfo: [0; 3],
        }
    }

    /// As `Driver::handle_one`, for the controllers that reach a sounding voice.
    fn controller(&mut self, num: u8, val: u8) {
        let g = &mut self.gain;
        match num {
            7 => (g[0], g[1]) = (val, 0),
            39 => g[1] = val,
            11 => (g[2], g[3]) = (val, 0),
            43 => g[3] = val,
            10 => (g[4], g[5]) = (val, 0),
            42 => g[5] = val,
            67 => g[6] = val,
            71..=75 => self.sound[(num - 71) as usize] = val,
            1 => (self.lfo[0], self.lfo[1]) = (val, 0),
            33 => self.lfo[1] = val,
            92 => self.lfo[2] = val,
            6 => match self.rpn {
                0 => self.bend_range = val as f64,
                1 => self.fine_tune_raw = (self.fine_tune_raw & 0x7F) | ((val as u16) << 7),
                2 => self.coarse_tune = val as f64 - 64.0,
                _ => {}
            },
            38 => match self.rpn {
                0 => self.bend_range = self.bend_range.trunc() + val as f64 / 100.0,
                1 => self.fine_tune_raw = (self.fine_tune_raw & 0x3F80) | val as u16,
                _ => {}
            },
            96 if self.rpn == 0 => self.bend_range = (self.bend_range + 1.0).min(127.0),
            97 if self.rpn == 0 => self.bend_range = (self.bend_range - 1.0).max(0.0),
            98 | 99 => self.rpn = RPN_NONE,
            100 => self.rpn = (self.rpn_kept() & 0x3F80) | val as u16,
            101 => self.rpn = (self.rpn_kept() & 0x7F) | ((val as u16) << 7),
            121 => {
                self.bend = 0;
                self.rpn = RPN_NONE;
                (g[2], g[3], g[6]) = (127, 0, 0);
                (self.lfo[0], self.lfo[1]) = (0, 0);
            }
            _ => {}
        }
    }

    fn rpn_kept(&self) -> u16 {
        if self.rpn == RPN_NONE {
            0
        } else {
            self.rpn
        }
    }

    /// What of this reaches a voice.
    fn heard(&self, ch: u8) -> Heard {
        // `Driver::refresh_bend`.
        let semitones = (self.bend as f64 / 8192.0) * self.bend_range
            + self.coarse_tune
            + (self.fine_tune_raw as f64 - 8192.0) / 8192.0 * 100.0 / 100.0;
        // [3]
        let own = self.lfo != [0; 3] || self.sound[1] >> SOUND_CC_SHIFT != 64 >> SOUND_CC_SHIFT;
        Heard {
            pitch: crate::fixed::bend_factor(semitones),
            gain: self.gain,
            sound: self.sound.map(|v| v >> SOUND_CC_SHIFT),
            own: if own { ch as u16 + 1 } else { 0 },
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Heard {
    pitch: u32,
    gain: [u8; 7],
    sound: [u8; 5],
    own: u16,
}

/// Never: two channels that differ.
const APART: u64 = u64::MAX;

/// Every channel's controllers, and for each two channels the tick from the end of \[4\]
pub(crate) struct Agreement {
    controls: Vec<Controls>,
    heard: Vec<Heard>,
    /// `since[a * CHANNELS + b]`, and the same the other way round.
    since: Vec<u64>,
    /// Channels compared: a file's first few multiples of 16, grown as the driver \[5\]
    live: usize,
    /// Channels a controller reached on the tick being read, and those CC120 did.
    dirty: Vec<u8>,
    cut: Vec<u8>,
}

impl Agreement {
    pub fn new() -> Self {
        let mut a = Agreement {
            controls: vec![Controls::power_on(); CHANNELS],
            heard: vec![Controls::power_on().heard(0); CHANNELS],
            since: vec![APART; CHANNELS * CHANNELS],
            live: 0,
            dirty: Vec::new(),
            cut: Vec::new(),
        };
        a.load(&[], 0);
        a
    }

    /// Start again from these controllers, with `live` channels covered. Two \[6\]
    pub fn load(&mut self, controls: &[Controls], live: usize) {
        self.dirty.clear();
        self.cut.clear();
        self.controls.fill(Controls::power_on());
        self.controls[..controls.len()].copy_from_slice(controls);
        for (ch, c) in self.controls.iter().enumerate() {
            self.heard[ch] = c.heard(ch as u8);
        }
        self.live = 0;
        self.cover(live, 0);
    }

    /// Compare `live` channels, the new ones from the end of `tick` on.
    #[cold]
    fn cover(&mut self, live: usize, tick: u64) {
        for a in self.live..live {
            for b in 0..live {
                let v = if self.heard[a] == self.heard[b] { tick } else { APART };
                self.since[a * CHANNELS + b] = v;
                self.since[b * CHANNELS + a] = v;
            }
            self.since[a * CHANNELS + a] = 0;
        }
        self.live = live;
    }

    /// An event on `tick`, which `settle` has not been called past.
    #[inline]
    pub fn event(&mut self, ev: &Event, tick: u64) {
        let ch = match *ev {
            Event::NoteOn { ch, .. } | Event::NoteOff { ch, .. } => {
                if ch as usize >= self.live {
                    self.cover((ch as usize / 16 + 1) * 16, tick);
                }
                return;
            }
            Event::Cc { ch, .. } | Event::PitchBend { ch, .. } => ch,
            _ => return,
        };
        if ch as usize >= self.live {
            self.cover((ch as usize / 16 + 1) * 16, tick);
        }
        match *ev {
            Event::Cc { num: 120, .. } => {
                if !self.cut.contains(&ch) {
                    self.cut.push(ch);
                }
                return;
            }
            Event::Cc { num, val, .. } => self.controls[ch as usize].controller(num, val),
            Event::PitchBend { val, .. } => self.controls[ch as usize].bend = val,
            _ => {}
        }
        if !self.dirty.contains(&ch) {
            self.dirty.push(ch);
        }
    }

    /// `tick` is over: compare what it left. Channels that moved together never \[7\]
    #[inline]
    pub fn settle(&mut self, tick: u64) {
        if !self.dirty.is_empty() || !self.cut.is_empty() {
            self.compare(tick);
        }
    }

    fn compare(&mut self, tick: u64) {
        let (heard, controls) = (&mut self.heard, &self.controls);
        self.dirty.retain(|&c| {
            let now = controls[c as usize].heard(c);
            std::mem::replace(&mut heard[c as usize], now) != now
        });
        for &a in &self.dirty {
            let a = a as usize;
            for b in 0..self.live {
                let same = self.heard[a] == self.heard[b];
                for i in [a * CHANNELS + b, b * CHANNELS + a] {
                    if !same {
                        self.since[i] = APART;
                    } else if self.since[i] == APART {
                        self.since[i] = tick;
                    }
                }
            }
        }
        // [8]
        for &a in &self.cut {
            for b in 0..self.live {
                if !self.cut.contains(&(b as u8)) {
                    for i in [a as usize * CHANNELS + b, b * CHANNELS + a as usize] {
                        if self.since[i] != APART {
                            self.since[i] = tick + 1;
                        }
                    }
                }
            }
        }
        self.dirty.clear();
        self.cut.clear();
    }

    /// The channel to file a note-on of `ch` struck on `tick` under: `first` if the \[9\]
    pub fn class(&self, ch: u8, first: u8, tick: u64) -> u8 {
        let row = &self.since[ch as usize * CHANNELS..][..self.live];
        if row[first as usize] <= tick {
            return first;
        }
        row.iter().position(|&s| s <= tick).map_or(ch, |c| c as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cc(ch: u8, num: u8, val: u8) -> Event {
        Event::Cc { ch, num, val }
    }

    /// Together, apart, together again, and moving on one tick in either order.
    #[test]
    fn channels_agree_from_when_they_last_differed() {
        let mut a = Agreement::new();
        let on = Event::NoteOn { ch: 0, key: 60, vel: 100 };
        a.event(&on, 5);
        assert_eq!((a.class(3, 0, 5), a.class(3, 0, 4)), (0, 3), "covered on tick 5");
        a.event(&cc(0, 7, 50), 10);
        a.settle(10);
        assert_eq!(a.class(0, 3, 20), 0);
        assert_eq!(a.class(4, 0, 20), 1, "the lowest that agrees");
        a.event(&cc(3, 7, 50), 30);
        a.settle(30);
        assert_eq!((a.class(3, 0, 30), a.class(3, 0, 29)), (0, 3));
        // Both move on one tick: no parting.
        a.event(&cc(3, 10, 20), 40);
        a.event(&cc(0, 10, 20), 40);
        a.settle(40);
        assert_eq!(a.class(3, 0, 30), 0);
        // One goes away and comes back within a tick.
        a.event(&cc(3, 10, 21), 50);
        a.event(&cc(3, 10, 20), 50);
        a.settle(50);
        assert_eq!(a.class(3, 0, 30), 0);
        // A cut on one parts them for the notes sounding then, and only those.
        a.event(&cc(3, 120, 0), 60);
        a.settle(60);
        assert_eq!((a.class(3, 0, 60), a.class(3, 0, 61)), (3, 0));
        a.event(&cc(3, 120, 0), 70);
        a.event(&cc(0, 120, 0), 70);
        a.settle(70);
        assert_eq!(a.class(3, 0, 61), 0);
        // An LFO, or a release of its own, is like no other channel's.
        for num in [1, 92, 72] {
            for ch in [0, 3] {
                a.event(&cc(ch, num, 90), 80);
            }
            a.settle(80);
            assert_eq!(a.class(3, 0, 100), 3, "CC{num}");
            for ch in [0, 3] {
                a.event(&cc(ch, num, if num == 72 { 64 } else { 0 }), 80);
            }
            a.settle(80);
        }
    }

    /// The controllers here against the driver's own: random ones on four channels, \[10\]
    #[test]
    fn it_hears_what_the_driver_hears() {
        let mut x = 0x1234_5678_9ABC_DEFFu64;
        let mut rnd = move |n: u64| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) % n
        };
        let (mut same, mut differ) = (0, 0);
        for _ in 0..300 {
            let mut a = Agreement::new();
            let mut d = crate::driver::ControlProbe::new();
            // Few enough controllers and values that channels often meet.
            let kinds = [7, 39, 10, 42, 11, 43, 67, 71, 73, 74, 75, 100, 101, 6, 38, 96, 97, 98, 121, 5, 64];
            let few = [kinds[rnd(21) as usize], kinds[rnd(21) as usize], 100, 6, 200];
            for tick in 0..60 {
                let ch = rnd(4) as u8;
                let ev = match few[rnd(5) as usize] {
                    200 => Event::PitchBend { ch, val: [0, 4096, -8192][rnd(3) as usize] },
                    // [11]
                    num @ (39 | 42 | 43) => cc(ch, num, [0, 3, 5, 65][rnd(4) as usize]),
                    num => cc(ch, num, [0, 1, 2, 64, 100][rnd(5) as usize]),
                };
                a.event(&ev, tick);
                a.settle(tick);
                d.event(ev);
                for p in 0..4u8 {
                    assert_eq!(a.controls[p as usize], d.controls(p), "{ev:?}");
                    for q in 0..p {
                        let (at, to) = (d.published(p), d.published(q));
                        let (alike, want) = (a.since[p as usize * CHANNELS + q as usize] != APART, at == to);
                        let silent = at.0[1..] == [0, 0];
                        assert!(alike == want || want && silent, "{ev:?}, {p} and {q}: {alike}, {at:?} and {to:?}");
                        same += want as u32;
                        differ += !want as u32;
                    }
                }
            }
        }
        assert!(same > 10_000 && differ > 10_000, "{same} alike, {differ} not");
    }
}
