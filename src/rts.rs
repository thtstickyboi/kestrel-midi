// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Real time playback simulation, `Config::rts`: an offline render whose events \[1\]

use crate::phase::splitmix;
use anyhow::{bail, Result};

/// Frames between two draws of the slow part of the wobble: 133 ms at 60 Hz.
const WOBBLE: u64 = 8;
/// How long a hitch holds everything up, in seconds, least and most.
const HITCH_SECS: (f64, f64) = (0.05, 0.25);

/// `--rts-hz` and `--rts-tol` by default, the user's choice (2026-12-23).
pub const HZ_DEFAULT: f64 = 60.0;
pub const TOLERANCE_DEFAULT: f64 = 50.0;

/// The player to imitate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Frames a second, on average.
    pub hz: f64,
    /// The total a frame's length may vary by, in percent of the average length: \[2\]
    pub tolerance: f64,
    /// Which sequence of frames. Any two seeds are unrelated.
    pub seed: u64,
    /// Hitches a minute, on average.
    pub hitches: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { hz: HZ_DEFAULT, tolerance: TOLERANCE_DEFAULT, seed: 0, hitches: 0.0 }
    }
}

impl Settings {
    pub fn validate(&self) -> Result<()> {
        if !(1.0..=1000.0).contains(&self.hz) {
            bail!("--rts-hz {} must be from 1 to 1000", self.hz);
        }
        if !(0.0..=200.0).contains(&self.tolerance) {
            bail!("--rts-tol {} must be a percentage from 0 to 200", self.tolerance);
        }
        if !(0.0..=120.0).contains(&self.hitches) {
            bail!("--rts-hitch {} must be from 0 to 120 a minute", self.hitches);
        }
        Ok(())
    }
}

/// A [`Settings`] at a sample rate.
#[derive(Debug, Clone)]
pub struct Player {
    seed: u64,
    /// Audio frames in an average video frame.
    gap: f64,
    /// The most each part of the offset moves a boundary, in video frames.
    fast: f64,
    slow: f64,
    /// The chance that a hitch starts at a boundary. Zero is none.
    hitch: f64,
    /// `HITCH_SECS` in video frames.
    hitch_len: (f64, f64),
}

/// What a draw is for, so that two at one index are unrelated.
const FAST: u64 = 1;
const SLOW: u64 = 2;
const HITCH: u64 = 3;
const HITCH_LEN: u64 = 4;

impl Player {
    pub fn new(s: &Settings, sample_rate: u32) -> Self {
        // The most a frame may be off by, to either side.
        let off = s.tolerance / 100.0 / 2.0;
        Player {
            seed: s.seed,
            gap: sample_rate as f64 / s.hz,
            // [3]
            fast: off / 2.0 / 2.0,
            slow: off / 2.0 / 2.0 * WOBBLE as f64,
            hitch: s.hitches / 60.0 / s.hz,
            hitch_len: (HITCH_SECS.0 * s.hz, HITCH_SECS.1 * s.hz),
        }
    }

    /// A number from 0 up to 1, for `index` and `what` it is for.
    fn draw(&self, what: u64, index: u64) -> f64 {
        let h = splitmix(self.seed ^ splitmix(index ^ (what << 60)));
        (h >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The audio frame of boundary `i`. Never before the one before it.
    fn boundary(&self, i: u64) -> u64 {
        let signed = |what, index| 2.0 * self.draw(what, index) - 1.0;
        let (n, part) = (i / WOBBLE, (i % WOBBLE) as f64 / WOBBLE as f64);
        let (a, b) = (signed(SLOW, n), signed(SLOW, n + 1));
        let offset = self.fast * signed(FAST, i) + self.slow * (a + (b - a) * part);
        // A cast to `u64` takes what is before the start to the start.
        ((i as f64 + offset) * self.gap).ceil() as u64
    }

    /// How many boundaries the hitch that starts at `s` lasts, if one does.
    fn hitch_at(&self, s: u64) -> Option<u64> {
        let (least, most) = self.hitch_len;
        (self.draw(HITCH, s) < self.hitch).then(|| (least + (most - least) * self.draw(HITCH_LEN, s)).ceil() as u64)
    }

    /// The boundary a hitch that covers `i` ends at, if one covers it.
    fn hitched(&self, i: u64) -> Option<u64> {
        if self.hitch <= 0.0 {
            return None;
        }
        let first = i.saturating_sub(self.hitch_len.1.ceil() as u64);
        (first..i).filter_map(|s| Some(s + self.hitch_at(s)?)).filter(|&end| end > i).max()
    }

    /// The audio frame an event due at `frame` is delivered on: the first \[4\]
    pub fn deliver(&self, frame: u64) -> u64 {
        if frame == 0 {
            return 0;
        }
        // [5]
        let mut i = (frame as f64 / self.gap - self.fast - self.slow - 1.0).max(0.0) as u64;
        while self.boundary(i) < frame {
            i += 1;
        }
        while let Some(end) = self.hitched(i) {
            i = end;
        }
        self.boundary(i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    fn settings() -> [Settings; 9] {
        [
            (60.0, 50.0, 0, 0.0),
            (60.0, 50.0, 7, 0.0),
            (60.0, 0.0, 0, 0.0),
            (90.0, 150.0, 1, 0.0),
            (24.0, 200.0, 2, 0.0),
            (1.0, 200.0, 3, 0.0),
            (60.0, 50.0, 0, 20.0),
            (1000.0, 50.0, 4, 120.0),
            (24.0, 200.0, 5, 120.0),
        ]
        .map(|(hz, tolerance, seed, hitches)| Settings { hz, tolerance, seed, hitches })
    }

    /// A frame's length varies by the tolerance in all and by no more, and the \[6\]
    #[test]
    fn frames_keep_to_the_rate_and_the_tolerance() {
        for s in settings() {
            let p = Player::new(&s, RATE);
            let gap = RATE as f64 / s.hz;
            let allowed = gap * s.tolerance / 100.0;
            // From where no offset can reach back past the start.
            let mut was = p.boundary(4);
            let (mut short, mut long) = (f64::MAX, 0.0f64);
            for i in 5..100_000 {
                let at = p.boundary(i);
                let len = at.checked_sub(was).expect("a boundary before the last one") as f64;
                (short, long) = (short.min(len), long.max(len));
                was = at;
            }
            // A frame of rounding at either end.
            assert!(short > gap - allowed / 2.0 - 1.0 && long < gap + allowed / 2.0 + 1.0, "{s:?}: {short} to {long}");
            assert!(long - short >= 0.7 * allowed, "{s:?}: {short} to {long} uses too little of the tolerance");
            let off = (was as f64 / gap - 99_999.0).abs();
            assert!(off < 3.0, "{s:?}: {off} frames of drift");
        }
    }

    /// Against the definition: the first boundary at or after the event, of those \[7\]
    #[test]
    fn an_event_is_delivered_at_the_first_boundary_from_its_time_on() {
        for s in settings() {
            let p = Player::new(&s, RATE);
            let n = (30.0 * s.hz) as u64;
            let mut covered = vec![false; n as usize + 400];
            for s in 0..n {
                for k in s + 1..s + p.hitch_at(s).unwrap_or(1) {
                    covered[k as usize] = true;
                }
            }
            assert_eq!(covered.contains(&true), s.hitches > 0.0, "{s:?}");
            let open = (0..n).filter(|&i| !covered[i as usize]);
            let all: Vec<u64> = std::iter::once(0).chain(open.map(|i| p.boundary(i))).collect();
            let mut k = 0;
            for frame in (0..all[all.len() - 1]).step_by(7) {
                while all[k] < frame {
                    k += 1;
                }
                assert_eq!(p.deliver(frame), all[k], "{s:?}: frame {frame}");
            }
        }
    }

    #[test]
    fn a_seed_picks_the_sequence() {
        let at = |seed| {
            let p = Player::new(&Settings { seed, ..Settings::default() }, RATE);
            (100..1100).map(|i| p.boundary(i)).collect::<Vec<_>>()
        };
        let same = at(3).iter().zip(at(4)).filter(|(a, b)| **a == *b).count();
        assert!(same < 50, "{same} of 1000 boundaries are the same under two seeds");
    }

    #[test]
    fn settings_out_of_range_are_refused() {
        assert!(Settings::default().validate().is_ok());
        for (hz, tolerance) in [(0.0, 50.0), (f64::NAN, 50.0), (1001.0, 50.0), (60.0, -1.0), (60.0, 201.0), (60.0, f64::NAN)] {
            assert!(Settings { hz, tolerance, ..Settings::default() }.validate().is_err(), "{hz} {tolerance}");
        }
        for hitches in [-1.0, 121.0, f64::NAN] {
            assert!(Settings { hitches, ..Settings::default() }.validate().is_err(), "{hitches}");
        }
    }
}
