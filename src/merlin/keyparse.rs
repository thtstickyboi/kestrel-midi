// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Merlin's own MIDI front end for the per-key render: the file read straight \[1\]

use crate::bank::Bank;
use crate::config::Config;
use crate::merlin::keyrec::Strike;
use crate::merlin::keystore::Ev;
use crate::midi::{Division, Event, SmfHeader, TempoClock, TrackReader};
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Count buckets to a quarter note: a sixty-fourth note, the finest a window \[2\]
pub const BUCKETS_PER_QN: u64 = 16;

/// MIDI keys.
const KEYS: usize = 128;

/// No pairing: a key outside the group.
const NONE: u8 = u8::MAX;
/// The read windows a group pass holds for all its tracks together. It runs \[3\]
const EXTRACT_READ_BUDGET: u64 = crate::midi::READ_BUDGET / 4;

/// Channels once ports are folded in: 16 ports of 16.
const CHANNELS: usize = 256;

/// What a controller does to note ends, in stream order with the tempo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ctl {
    Tempo(u32),
    Sustain(bool),
    Sostenuto(bool),
    /// CC120.
    SoundOff,
    /// CC121.
    Reset,
    /// CC123 to 127.
    NotesOff,
    /// Any other channel event, for the channel state records read.
    Chan(Event),
}

/// An event's place in the stream: the merge takes ticks in order, ties by \[4\]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Place {
    tick: u64,
    track: u32,
    seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CtlEv {
    at: Place,
    ch: u8,
    ctl: Ctl,
}

/// A controller on disk.
const CTL_BYTES: usize = 32;

impl CtlEv {
    /// The bytes of a controller in a run on disk.
    fn pack(&self) -> [u8; CTL_BYTES] {
        let (tag, a, b, d, c): (u8, u8, u8, u8, i32) = match self.ctl {
            Ctl::Tempo(us) => (0, 0, 0, 0, us as i32),
            Ctl::Sustain(down) => (1, down as u8, 0, 0, 0),
            Ctl::Sostenuto(down) => (2, down as u8, 0, 0, 0),
            Ctl::SoundOff => (3, 0, 0, 0, 0),
            Ctl::Reset => (4, 0, 0, 0, 0),
            Ctl::NotesOff => (5, 0, 0, 0, 0),
            Ctl::Chan(Event::Cc { num, val, .. }) => (6, num, val, 0, 0),
            Ctl::Chan(Event::Program { val, .. }) => (7, val, 0, 0, 0),
            Ctl::Chan(Event::PitchBend { val, .. }) => (8, 0, 0, 0, val as i32),
            Ctl::Chan(Event::DrumPart { map, .. }) => (9, map, 0, 0, 0),
            Ctl::Chan(Event::Tune { pc, units, .. }) => (10, pc, 0, 0, units),
            Ctl::Chan(Event::KeyTune { bank, prog, key, units }) => (11, bank, prog, key, units),
            Ctl::Chan(Event::ResetParts) => (12, 0, 0, 0, 0),
            Ctl::Chan(_) => unreachable!("`ctl_of` keeps no other event"),
        };
        let mut o = [0u8; CTL_BYTES];
        o[..8].copy_from_slice(&self.at.tick.to_le_bytes());
        o[8..16].copy_from_slice(&self.at.seq.to_le_bytes());
        o[16..20].copy_from_slice(&self.at.track.to_le_bytes());
        o[20..24].copy_from_slice(&c.to_le_bytes());
        o[24] = self.ch;
        o[25] = tag;
        o[26] = a;
        o[27] = b;
        o[28] = d;
        o
    }

    fn unpack(b: &[u8]) -> Self {
        let word = |r: std::ops::Range<usize>| -> [u8; 8] {
            let mut w = [0u8; 8];
            w[..r.len()].copy_from_slice(&b[r]);
            w
        };
        let at = Place { tick: u64::from_le_bytes(word(0..8)), seq: u64::from_le_bytes(word(8..16)), track: u64::from_le_bytes(word(16..20)) as u32 };
        let c = u64::from_le_bytes(word(20..24)) as u32 as i32;
        let (ch, x, y, z) = (b[24], b[26], b[27], b[28]);
        let ctl = match b[25] {
            0 => Ctl::Tempo(c as u32),
            1 => Ctl::Sustain(x != 0),
            2 => Ctl::Sostenuto(x != 0),
            3 => Ctl::SoundOff,
            4 => Ctl::Reset,
            5 => Ctl::NotesOff,
            6 => Ctl::Chan(Event::Cc { ch, num: x, val: y }),
            7 => Ctl::Chan(Event::Program { ch, val: x }),
            8 => Ctl::Chan(Event::PitchBend { ch, val: c as i16 }),
            9 => Ctl::Chan(Event::DrumPart { ch, map: x }),
            10 => Ctl::Chan(Event::Tune { ch, pc: x, units: c }),
            11 => Ctl::Chan(Event::KeyTune { bank: x, prog: y, key: z, units: c }),
            _ => Ctl::Chan(Event::ResetParts),
        };
        Self { at, ch, ctl }
    }
}

/// Controllers a track holds before it hands them to the scan's `CtlSink`.
const CTL_TRACK_BATCH: usize = 1 << 16;

/// Controllers of one run read at a time.
const CTL_READ: usize = 1 << 16;

/// A channel's pitch along the song as a clock: `tau` is how far a note on it \[5\]
#[derive(Clone, Debug)]
pub struct Warp {
    /// Each stretch of one pitch: its first frame, `tau` there, `tau` a frame.
    at: Vec<(u64, f64, f64)>,
    gain: Option<Arc<GainCurve>>,
    /// `runs` of the last frames asked for: every key of the channel asks for the same ones.
    kept: std::sync::OnceLock<Arc<KeptRuns>>,
}

/// A clock's `runs`, kept while the clock lives.
#[derive(Debug)]
struct KeptRuns {
    /// `runs`' own `lo`, `hi` and `most`.
    of: (u64, u64, u64),
    runs: Vec<[u32; 9]>,
}

/// Bytes of kept runs in every render under way, and the most: past it, a clock lists them again for each key.
static KEPT_RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const KEPT_RUNS_MOST: usize = 256 << 20;

impl Drop for KeptRuns {
    fn drop(&mut self) {
        KEPT_RUNS.fetch_sub(std::mem::size_of_val(&self.runs[..]), std::sync::atomic::Ordering::Relaxed);
    }
}

impl Default for Warp {
    fn default() -> Self {
        Self { at: vec![(0, 0.0, 1.0)], gain: None, kept: Default::default() }
    }
}

/// A channel's gain along the song, ramped a gate tile at a time as the \[6\]
#[derive(Clone, Debug)]
pub struct GainCurve {
    /// The gate tile, in frames.
    tile: u64,
    /// Row `k` onwards is `[l, r]`: each change, by tile, in order. The first \[7\]
    rows: Vec<(u64, [f32; 2])>,
    /// The frame of every change, in order: what decides which notes it \[8\]
    frames: Vec<u64>,
}

impl GainCurve {
    fn new(tile: u64, at_rest: [f32; 2]) -> Self {
        Self { tile: tile.max(1), rows: vec![(0, at_rest)], frames: Vec::new() }
    }

    /// From frame `frame` on, the channel's gain is `g`, which differs from \[9\]
    fn change(&mut self, frame: u64, g: [f32; 2]) {
        if self.frames.last() != Some(&frame) {
            self.frames.push(frame);
        }
        // [10]
        let k = (frame / self.tile).saturating_sub(1);
        let last = self.rows.last_mut().expect("a first row");
        if last.0 == k {
            last.1 = g;
            // Back to what the row before said: no change at all.
            let n = self.rows.len();
            if n > 1 && self.rows[n - 2].1.map(f32::to_bits) == g.map(f32::to_bits) {
                self.rows.pop();
            }
        } else if last.1.map(f32::to_bits) != g.map(f32::to_bits) {
            self.rows.push((k, g));
        }
    }

    /// Whether it ever moves. A change folded into row 0 still counts: it \[11\]
    pub fn moves_at_all(&self) -> bool {
        !self.frames.is_empty()
    }

    /// Whether `other` is the same gain at every frame, to the bit: two \[12\]
    pub fn same(&self, other: &GainCurve) -> bool {
        self.tile == other.tile && self.rows.len() == other.rows.len() && self.rows.iter().zip(&other.rows).all(|(a, b)| a.0 == b.0 && a.1.map(f32::to_bits) == b.1.map(f32::to_bits))
    }

    /// Whether the gain changes after frame `a`, up to frame `b`: a note \[13\]
    pub fn moves(&self, a: u64, b: u64) -> bool {
        let i = self.frames.partition_point(|&f| f <= a);
        self.frames.get(i).is_some_and(|&f| f <= b)
    }

    /// Every row from tile 0 to the last change, for the device's mix.
    pub fn dense(&self) -> Vec<[f32; 2]> {
        let last = self.rows.last().map_or(0, |r| r.0);
        let mut out = Vec::with_capacity(last as usize + 1);
        for w in self.rows.windows(2) {
            out.extend(std::iter::repeat_n(w[0].1, (w[1].0 - w[0].0) as usize));
        }
        out.push(self.rows.last().expect("a first row").1);
        out
    }

    fn row(&self, k: u64) -> [f32; 2] {
        self.rows[self.rows.partition_point(|r| r.0 <= k) - 1].1
    }

    /// The gain at frame `f` and what it adds a frame, for the rest of `f`'s \[14\]
    fn at(&self, f: u64) -> ([f32; 2], [f32; 2]) {
        let k = f / self.tile;
        let (a, b) = (self.row(k.saturating_sub(1)), self.row(k));
        if a.map(f32::to_bits) == b.map(f32::to_bits) {
            return (a, [0.0; 2]);
        }
        let inv = 1.0 / self.tile as f32;
        let d = [(b[0] - a[0]) * inv, (b[1] - a[1]) * inv];
        let i = (f - k * self.tile) as f32;
        ([a[0] + d[0] * i, a[1] + d[1] * i], d)
    }

    /// The first frame after `f` where the gain stops or starts moving.
    fn next_edge(&self, f: u64) -> u64 {
        let k = f / self.tile;
        // [15]
        let ramps = |k: u64| self.row(k.saturating_sub(1)).map(f32::to_bits) != self.row(k).map(f32::to_bits);
        if ramps(k) {
            return (k + 1) * self.tile;
        }
        let i = self.rows.partition_point(|r| r.0 <= k);
        self.rows.get(i).map_or(u64::MAX, |r| r.0 * self.tile)
    }
}

/// A channel's LFOs as `Driver::apply_modulation` lays them over it: one \[16\]
#[derive(Clone, Debug)]
pub struct Lfo {
    tile: u64,
    tile_seconds: f64,
    /// The last frame worth a value: past the stream's end by what a tail may \[17\]
    end: u64,
    /// Each change of the controls: its frame, vibrato in cents, tremolo \[18\]
    at: Vec<(u64, f64, f64, f64)>,
}

impl Lfo {
    /// Whether the vibrato is ever up.
    pub fn vibrato(&self) -> bool {
        self.at.iter().any(|a| a.1 > 0.0)
    }

    /// Whether the tremolo is ever up.
    pub fn tremolo(&self) -> bool {
        self.at.iter().any(|a| a.2 > 0.0)
    }

    /// Every tile `k` to the end: `(k, vibrato cents, tremolo depth, sin of \[19\]
    pub fn tiles(&self) -> impl Iterator<Item = (u64, f64, f64, f64)> + '_ {
        let (mut phase, mut i) = (0f64, 0usize);
        (0..=self.end / self.tile).map(move |k| {
            let at = k * self.tile;
            while i + 1 < self.at.len() && self.at[i + 1].0 <= at {
                i += 1;
            }
            let (_, vib, trem, rate) = self.at[i];
            let s = (phase * std::f64::consts::TAU).sin();
            phase = (phase + rate * self.tile_seconds).fract();
            (k, vib, trem, s)
        })
    }
}

impl GainCurve {
    /// The tremolo of `lfo` multiplied in: the gain at each knot (frame `j * \[20\]
    fn tremolo(&mut self, lfo: &Lfo) {
        let mut rows: Vec<(u64, [f32; 2])> = Vec::new();
        let mut frames: Vec<u64> = Vec::new();
        let push = |rows: &mut Vec<(u64, [f32; 2])>, m: u64, g: [f32; 2]| {
            if rows.last().is_none_or(|r| r.1.map(f32::to_bits) != g.map(f32::to_bits)) {
                rows.push((m, g));
            }
        };
        // Row m is the knot at frame (m + 1) * tile, and row 0 the start.
        for (j, _, trem, s) in lfo.tiles().skip(1) {
            let m = j - 1;
            let f = if trem > 0.0 { (1.0 - trem + trem * s) as f32 } else { 1.0 };
            let g = self.row(m);
            push(&mut rows, m, [g[0] * f, g[1] * f]);
            if trem > 0.0 {
                frames.push(j * self.tile);
            }
        }
        // Rows past the LFO's end are the curve's own.
        let last = rows.last().map_or(0, |r| r.0);
        let tail: Vec<(u64, [f32; 2])> = self.rows.iter().filter(|r| r.0 > last).copied().collect();
        for (k, g) in tail {
            push(&mut rows, k, g);
        }
        frames.extend_from_slice(&self.frames);
        frames.sort_unstable();
        frames.dedup();
        self.rows = rows;
        self.frames = frames;
    }
}

impl Warp {
    /// This clock, reading back a pass at unity channel gain under `gain`.
    pub fn with_gain(&self, gain: Arc<GainCurve>) -> Self {
        Self { at: self.at.clone(), gain: Some(gain), kept: Default::default() }
    }

    /// From `frame` on the pitch is `ratio`. Frames arrive in order.
    fn change(&mut self, frame: u64, ratio: f64) {
        self.kept.take();
        let &(f0, t0, r0) = self.at.last().expect("a first stretch");
        if frame == f0 {
            self.at.last_mut().expect("a first stretch").2 = ratio;
        } else {
            self.at.push((frame, t0 + (frame - f0) as f64 * r0, ratio));
        }
    }

    /// Whether it ever moves.
    pub fn moves_at_all(&self) -> bool {
        self.at.len() > 1
    }

    /// Whether `other` keeps the same time at every frame, to the bit.
    pub fn same_clock(&self, other: &Warp) -> bool {
        self.at.len() == other.at.len() && self.at.iter().zip(&other.at).all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits() && a.2.to_bits() == b.2.to_bits())
    }

    fn stretch(&self, f: u64) -> usize {
        self.at.partition_point(|s| s.0 <= f) - 1
    }

    /// `tau` at frame `f`.
    pub fn tau(&self, f: u64) -> f64 {
        let (f0, t0, r) = self.at[self.stretch(f)];
        t0 + (f - f0) as f64 * r
    }

    /// `tau` a frame at frame `f`: the pitch there, as a ratio.
    pub fn rate(&self, f: u64) -> f64 {
        self.at[self.stretch(f)].2
    }

    /// The frame at `tau`, not rounded.
    pub fn frame(&self, tau: f64) -> f64 {
        let (f0, t0, r) = self.at[self.at.partition_point(|s| s.1 <= tau).max(1) - 1];
        f0 as f64 + (tau - t0) / r
    }

    /// Whether the pitch changes after frame `a`, up to frame `b`.
    pub fn moves(&self, a: u64, b: u64) -> bool {
        self.stretch(a) != self.stretch(b)
    }

    /// `runs`, made once for all the keys of a channel (`KEPT_RUNS_MOST` in all): a channel that bends all
    /// the time has tens of thousands, and making them again for each key took longer than the rest of the render.
    pub fn runs_kept(&self, lo: u64, hi: u64, most: u64) -> std::borrow::Cow<'_, [[u32; 9]]> {
        use std::sync::atomic::Ordering::Relaxed;
        let of = (lo, hi, most);
        if let Some(k) = self.kept.get() {
            return if k.of == of { k.runs[..].into() } else { self.runs(lo, hi, most).into() };
        }
        let runs = self.runs(lo, hi, most);
        let bytes = std::mem::size_of_val(&runs[..]);
        if KEPT_RUNS.fetch_add(bytes, Relaxed) + bytes > KEPT_RUNS_MOST {
            KEPT_RUNS.fetch_sub(bytes, Relaxed);
            return runs.into();
        }
        // Another thread may have kept other frames meanwhile: asked again, those are not taken for these.
        let _ = self.kept.set(Arc::new(KeptRuns { of, runs }));
        self.runs_kept(lo, hi, most)
    }

    /// The song's frames `[lo, hi)` as runs of at most `most`, none across a \[21\]
    pub fn runs(&self, lo: u64, hi: u64, most: u64) -> Vec<[u32; 9]> {
        let mut out = Vec::new();
        let mut f = lo;
        while f < hi {
            let i = self.stretch(f);
            let (f0, t0, r) = self.at[i];
            let mut stop = self.at.get(i + 1).map_or(u64::MAX, |s| s.0);
            let (g, d) = match &self.gain {
                Some(c) => {
                    stop = stop.min(c.next_edge(f));
                    c.at(f)
                }
                None => ([1.0; 2], [0.0; 2]),
            };
            let n = most.min(stop - f).min(hi - f);
            let t = t0 + (f - f0) as f64 * r;
            let whole = t.floor();
            let b = |x: f32| x.to_bits();
            out.push([f as u32, whole as u32, b((t - whole) as f32), b(r as f32), n as u32, b(g[0]), b(g[1]), b(d[0]), b(d[1])]);
            f += n;
        }
        out
    }
}

/// Every note-on that glides (`Config::merlin_km_porta`), by where it is in the \[22\]
#[derive(Default)]
pub struct Glides {
    at: Vec<(Place, u16, u32, u16)>,
}

/// `Driver`'s `glide_pack`: the key glided from less the note's own in the low \[23\]
pub fn glide_pack(semitones: i32, cc5: u8) -> u16 {
    (semitones as i8 as u8 as u16) | ((cc5 as u16 & 0x7F) << 8)
}

/// `glide_pack` undone: `(semitones, cc5)`.
pub fn glide_unpack(g: u16) -> (i32, u8) {
    (g as u8 as i8 as i32, (g >> 8) as u8)
}

/// One event the glide scan walks: its place, and its order in its track.
#[derive(Clone, Copy)]
enum GlideEv {
    Note { ch: u8, key: u8 },
    Cc { ch: u8, num: u8, val: u8 },
    Reset { ch: u8 },
}

impl Glides {
    pub fn is_empty(&self) -> bool {
        self.at.is_empty()
    }

    /// Note-ons that glide.
    pub fn len(&self) -> usize {
        self.at.len()
    }

    /// The glide of the `occ`th note-on of `slot` at `at`, 0 for none.
    fn get(&self, at: Place, slot: u16, occ: u32) -> u16 {
        self.at.binary_search_by(|e| (e.0, e.1, e.2).cmp(&(at, slot, occ))).map_or(0, |i| self.at[i].3)
    }

    /// The scan: only when some channel turns CC65 on or names a CC84 key and \[24\]
    fn scan(path: &Path, header: &SmfHeader, window: usize, marks: &[CtlEv], cfg: &Config, watch: Option<&dyn Watch>) -> Result<Self> {
        let (mut asks, mut speed) = ([false; CHANNELS], [false; CHANNELS]);
        for m in marks {
            if let Ctl::Chan(Event::Cc { ch, num, val }) = m.ctl {
                match num {
                    65 if val >= 64 => asks[ch as usize] = true,
                    84 if val != 0 => asks[ch as usize] = true,
                    5 if val != 0 => speed[ch as usize] = true,
                    _ => {}
                }
            }
        }
        let need: Vec<bool> = (0..CHANNELS).map(|c| asks[c] && speed[c]).collect();
        if !need.iter().any(|&n| n) {
            return Ok(Self::default());
        }
        let t = std::time::Instant::now();
        let every = cfg.merlin_told_events.max(1);
        let per: Vec<Vec<(Place, u64, GlideEv)>> = header
            .tracks
            .par_iter()
            .enumerate()
            .map(|(track, &(off, len))| -> Result<_> {
                let mut r = TrackReader::open(path, off, len, window)?;
                let (mut seq, mut ord) = (0u64, 0u64);
                let mut out = Vec::new();
                let mut scanned = 0u32;
                if watch.is_some_and(|w| w.stopped()) {
                    return Err(crate::merlin::progress::Cancelled.into());
                }
                while let Some(ev) = r.next_event() {
                    scanned += 1;
                    if scanned >= every {
                        scanned = 0;
                        if let Some(w) = watch {
                            w.extracted();
                            if w.stopped() {
                                return Err(crate::merlin::progress::Cancelled.into());
                            }
                        }
                    }
                    let at = Place { tick: r.tick, track: track as u32, seq };
                    let g = match ev {
                        Event::NoteOn { ch, key, vel } if vel > 0 => need[ch as usize].then_some(GlideEv::Note { ch, key: key & 127 }),
                        Event::NoteOn { .. } | Event::NoteOff { .. } => None,
                        _ => {
                            let g = match ctl_of(&ev) {
                                Some((ch, Ctl::Reset)) if need[ch as usize] => Some(GlideEv::Reset { ch }),
                                Some((_, Ctl::Chan(Event::Cc { ch, num: num @ (5 | 65 | 84), val }))) if need[ch as usize] => Some(GlideEv::Cc { ch, num, val }),
                                _ => None,
                            };
                            // A controller's place, as the pre-pass counts them.
                            if ctl_of(&ev).is_some() {
                                seq += 1;
                            }
                            g
                        }
                    };
                    if let Some(g) = g {
                        out.push((at, ord, g));
                        ord += 1;
                    }
                }
                Ok(out)
            })
            .collect::<Result<_>>()?;
        let mut evs: Vec<(Place, u64, GlideEv)> = per.into_iter().flatten().collect();
        evs.par_sort_unstable_by_key(|e| (e.0.tick, e.0.track, e.1));
        let glide = crate::porta::Glide::new(cfg);
        let (mut on, mut time, mut name, mut last) = ([false; CHANNELS], [0u8; CHANNELS], [0u8; CHANNELS], [u8::MAX; CHANNELS]);
        let mut at: Vec<(Place, u16, u32, u16)> = Vec::new();
        // Each slot's note-ons so far at the current place.
        let mut here: (Place, rustc_hash::FxHashMap<u16, u32>) = (Place { tick: u64::MAX, track: 0, seq: 0 }, Default::default());
        for (p, _, e) in evs {
            match e {
                GlideEv::Cc { ch, num, val } => match num {
                    5 => time[ch as usize] = val,
                    65 => on[ch as usize] = val >= 64,
                    _ => name[ch as usize] = val,
                },
                GlideEv::Reset { ch } => on[ch as usize] = false,
                GlideEv::Note { ch, key } => {
                    let c = ch as usize;
                    let slot = (c * KEYS + key as usize) as u16;
                    if here.0 != p {
                        here.0 = p;
                        here.1.clear();
                    }
                    let occ = here.1.entry(slot).or_insert(0);
                    let n = *occ;
                    *occ += 1;
                    let from = if name[c] != 0 {
                        name[c]
                    } else if on[c] {
                        last[c]
                    } else {
                        u8::MAX
                    };
                    name[c] = 0;
                    last[c] = key;
                    if from != u8::MAX && glide.frames(from as i32 - key as i32, time[c]) > glide.lead as u64 {
                        at.push((p, slot, n, glide_pack(from as i32 - key as i32, time[c])));
                    }
                }
            }
        }
        // [25]
        at.sort_unstable_by_key(|e| (e.0, e.1, e.2));
        log::info!("merlin key-major: {} note-ons glide (portamento), found in {:.2}s", at.len(), t.elapsed().as_secs_f64());
        Ok(Self { at })
    }
}

/// `Config::merlin_km_ctl_held`'s default: about 450 MiB.
pub const CTL_HELD: u32 = 8 << 20;

/// Controllers worth a note-on, for what a pass window holds.
const CTL_WEIGHT: u32 = 4;

/// The controllers on disk: runs, each sorted, each `(offset, bytes)`.
struct CtlDisk {
    file: std::fs::File,
    next: u64,
    runs: Vec<(u64, u64)>,
}

/// The scan's controllers: those in memory, and, past the budget and where \[26\]
#[derive(Default)]
struct CtlSink {
    held: Vec<CtlEv>,
    disk: Option<CtlDisk>,
    count: u64,
    /// The tempo changes and CC120s, which always stay here: what placing a \[27\]
    marks: Vec<CtlEv>,
    pitch: bool,
    /// With `gain`, what moves a channel's gain too.
    gain: bool,
    /// With `lfo`, the channel LFOs' controllers.
    lfo: bool,
    /// With `filter`, CC71 and CC74, which move every filter on a channel.
    filter: bool,
    /// With `porta`, CC5, CC65 and CC84, which say which channels glide.
    porta: bool,
    /// With `release`, CC72, which moves a release already falling.
    release: bool,
    /// With `envelope`, CC73 and CC75, which move an attack or decay under way.
    envelope: bool,
}

impl CtlSink {
    /// `evs` taken on. What is held past `budget` goes to a run; if it cannot, \[28\]
    fn add(&mut self, evs: &mut Vec<CtlEv>, budget: usize, dir: Option<&Path>) {
        self.count += evs.len() as u64;
        let (pitch, gain, lfo, filter, porta, release, envelope) = (self.pitch, self.gain, self.lfo, self.filter, self.porta, self.release, self.envelope);
        self.marks.extend(evs.iter().filter(|c| match c.ctl {
            Ctl::Tempo(_) | Ctl::SoundOff => true,
            Ctl::Reset => pitch || gain || lfo,
            Ctl::Chan(Event::PitchBend { .. }) => pitch,
            Ctl::Chan(Event::Cc { num, .. }) => {
                (pitch && matches!(num, 6 | 38 | 96..=101)) || (gain && matches!(num, 7 | 10 | 11 | 39 | 42 | 43 | 67)) || (lfo && matches!(num, 1 | 33 | 76 | 77 | 92)) || (filter && matches!(num, 71 | 74)) || (porta && matches!(num, 5 | 65 | 84)) || (release && num == 72) || (envelope && matches!(num, 73 | 75))
            }
            _ => false,
        }));
        self.held.append(evs);
        let Some(dir) = dir.filter(|_| self.held.len() >= budget) else { return };
        if self.disk.is_none() {
            match crate::merlin::keystore::temp_file(dir) {
                Ok(file) => self.disk = Some(CtlDisk { file, next: 0, runs: Vec::new() }),
                Err(e) => {
                    log::warn!("merlin's controllers stay in memory, as no file could be made for them: {e}");
                    return;
                }
            }
        }
        // By hand, not with rayon: this runs under the sink's lock, on a worker.
        self.held.sort_unstable_by_key(|c| c.at);
        let d = self.disk.as_mut().expect("made above");
        let mut bytes = Vec::with_capacity(self.held.len() * CTL_BYTES);
        for c in &self.held {
            bytes.extend_from_slice(&c.pack());
        }
        match crate::merlin::keystore::write_all_at(&d.file, &bytes, d.next) {
            Ok(()) => {
                d.runs.push((d.next, bytes.len() as u64));
                d.next += bytes.len() as u64;
                self.held.clear();
            }
            Err(e) => log::warn!("merlin's controllers stay in memory, as they could not be written: {e}"),
        }
    }
}

/// One run on disk as a pass walks it.
struct CtlRun {
    off: u64,
    left: u64,
    buf: Vec<CtlEv>,
    i: usize,
}

impl CtlRun {
    fn head(&mut self, file: &std::fs::File, bytes: &mut Vec<u8>) -> Result<Option<CtlEv>> {
        if self.i == self.buf.len() {
            if self.left == 0 {
                return Ok(None);
            }
            let n = self.left.min((CTL_READ * CTL_BYTES) as u64) as usize;
            bytes.resize(n, 0);
            crate::merlin::bucket::read_exact_at(file, bytes, self.off)?;
            self.off += n as u64;
            self.left -= n as u64;
            self.buf.clear();
            self.buf.extend(bytes.chunks_exact(CTL_BYTES).map(CtlEv::unpack));
            self.i = 0;
        }
        Ok(Some(self.buf[self.i]))
    }
}

/// A pass's walk along the file's controllers in stream order, a window at a \[29\]
struct CtlWalk<'a> {
    mem: &'a [CtlEv],
    file: Option<&'a std::fs::File>,
    runs: Vec<CtlRun>,
    bytes: Vec<u8>,
    out: Vec<CtlEv>,
}

impl<'a> CtlWalk<'a> {
    /// The controllers before tick `end`.
    fn window(&mut self, end: u64) -> Result<&[CtlEv]> {
        let Some(file) = self.file else {
            let n = self.mem.partition_point(|c| c.at.tick < end);
            let (now, rest) = self.mem.split_at(n);
            self.mem = rest;
            return Ok(now);
        };
        self.out.clear();
        loop {
            let mut best: Option<(usize, CtlEv)> = None;
            for i in 0..self.runs.len() {
                if let Some(c) = self.runs[i].head(file, &mut self.bytes)? {
                    if c.at.tick < end && best.is_none_or(|(_, b)| c.at < b.at) {
                        best = Some((i, c));
                    }
                }
            }
            let m = self.mem.first().copied().filter(|c| c.at.tick < end);
            match (m, best) {
                (Some(c), Some((_, b))) if c.at < b.at => {
                    self.out.push(c);
                    self.mem = &self.mem[1..];
                }
                (Some(c), None) => {
                    self.out.push(c);
                    self.mem = &self.mem[1..];
                }
                (_, Some((i, b))) => {
                    self.out.push(b);
                    self.runs[i].i += 1;
                }
                (None, None) => return Ok(&self.out),
            }
        }
    }
}

/// Windows that wait between one stage of a pass and the next.
const STAGE_AHEAD: usize = 2;

/// A window as each worker read it, by pairing.
type ReadBufs = Vec<Vec<Vec<NoteEv>>>;

/// A window merged, per pairing, and the counting sort's bins.
type MergeBufs = Vec<(Vec<NoteEv>, Vec<u32>)>;

/// `Config::merlin_told_events`' default: events a track's worker reads before \[30\]
pub const TOLD_EVERY: u32 = 1 << 20;

/// Who the pre-pass tells how it is getting on, and who can stop it. The \[31\]
pub trait Watch: Send + Sync {
    /// The pre-pass begins over `bytes` of tracks.
    fn begin(&self, bytes: u64);
    /// `bytes` more read and `notes` more note-ons counted, from any worker, at \[32\]
    fn tell(&self, bytes: u64, notes: u64) -> Result<()>;
    /// Whether the render has been stopped, which the passes after this one \[33\]
    fn stopped(&self) -> bool;
    /// An extraction window or a batch of input events on a reread. Neither \[34\]
    fn extracted(&self) {}
}

impl Watch for crate::merlin::progress::MerlinProgress {
    fn begin(&self, bytes: u64) {
        self.begin_arming(bytes);
    }

    fn tell(&self, bytes: u64, notes: u64) -> Result<()> {
        self.check()?;
        self.add_pre(bytes, notes);
        Ok(())
    }

    fn extracted(&self) {
        if let Some(t) = self.telemetry() {
            t.parser_steps.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn stopped(&self) -> bool {
        self.is_cancelled()
    }
}

/// What the pre-pass read.
pub struct Prepass {
    path: PathBuf,
    header: SmfHeader,
    /// The controllers in memory, sorted; with `ctl_disk`, the runs past them.
    ctls: Vec<CtlEv>,
    ctl_disk: Option<CtlDisk>,
    ctl_count: u64,
    /// Controllers per bucket, which a pass's windows are cut by too.
    ctl_counts: Vec<u32>,
    /// Each channel's CC120s, as frames in stream order. A note leaves pairing \[35\]
    cuts: std::sync::Arc<Vec<Vec<u64>>>,
    /// What placing each channel's pitch along the song needs, with \[36\]
    marks: Vec<CtlEv>,
    clock: TempoClock,
    /// Every key's note events, when they could be filed.
    store: Option<crate::merlin::keystore::KeyStore>,
    /// Note-ons per (bucket, key).
    counts: Vec<[u32; KEYS]>,
    bucket_ticks: u64,
    /// The tick of the stream's last event that is not a tempo change, the \[37\]
    last_tick: Option<u64>,
    /// A per-key render's progress and stop, which the pre-pass and the passes \[38\]
    watch: Option<Arc<dyn Watch>>,
    /// Frames the song runs, by its last event and its tempo changes.
    song_frames: u64,
    /// Every note-on that glides, with `Config::merlin_km_porta`.
    glides: std::sync::Arc<Glides>,
    /// Each channel's CC72 changes, `(frame, value)` in order, with \[39\]
    releases: std::sync::Arc<Vec<Vec<(u64, u8)>>>,
    /// Each channel's CC73/CC75 changes, `(frame, CC73, CC75)`, with \[40\]
    envelopes: std::sync::Arc<Vec<Vec<(u64, u8, u8)>>>,
    /// The tracks with note-offs and no note-on, in order (`ByTrack`).
    offs_only: std::sync::Arc<Vec<u32>>,
    pub notes: u64,
    pub events: u64,
    pub secs: f64,
}

/// One worker's share of the pre-pass.
#[derive(Default)]
struct TrackScan {
    counts: Vec<[u32; KEYS]>,
    ctls: Vec<u32>,
    last_tick: Option<u64>,
    offs_only: Vec<u32>,
    notes: u64,
    events: u64,
}

impl TrackScan {
    /// Two shares as one, into the larger table.
    fn merge(self, o: Self) -> Self {
        let (mut big, small) = if self.counts.len() >= o.counts.len() { (self, o) } else { (o, self) };
        for (to, from) in big.counts.iter_mut().zip(&small.counts) {
            for (t, &f) in to.iter_mut().zip(from) {
                *t = t.saturating_add(f);
            }
        }
        if big.ctls.len() < small.ctls.len() {
            big.ctls.resize(small.ctls.len(), 0);
        }
        for (t, &f) in big.ctls.iter_mut().zip(&small.ctls) {
            *t = t.saturating_add(f);
        }
        big.offs_only.extend(small.offs_only);
        big.notes += small.notes;
        big.events += small.events;
        big.last_tick = match (big.last_tick, small.last_tick) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        big
    }
}

fn ctl_of(ev: &Event) -> Option<(u8, Ctl)> {
    match *ev {
        Event::Tempo(us) => Some((0, Ctl::Tempo(us))),
        Event::Cc { ch, num, val } => match num {
            64 => Some((ch, Ctl::Sustain(val >= 64))),
            66 => Some((ch, Ctl::Sostenuto(val >= 64))),
            120 => Some((ch, Ctl::SoundOff)),
            121 => Some((ch, Ctl::Reset)),
            123..=127 => Some((ch, Ctl::NotesOff)),
            _ => Some((ch, Ctl::Chan(*ev))),
        },
        Event::Program { ch, .. } | Event::PitchBend { ch, .. } | Event::DrumPart { ch, .. } | Event::Tune { ch, .. } => Some((ch, Ctl::Chan(*ev))),
        Event::ResetParts | Event::KeyTune { .. } => Some((0, Ctl::Chan(*ev))),
        _ => None,
    }
}

impl Prepass {
    pub fn scan(path: &Path, cfg: &Config) -> Result<Self> {
        Self::scan_with(path, cfg, None, None, None)
    }

    /// `scan`, and every note event filed by key in a temporary file in `dir`. \[41\]
    pub fn scan_filed(path: &Path, cfg: &Config, dir: &Path) -> Result<Self> {
        Self::scan_watched(path, cfg, dir, None)
    }

    /// `scan_filed`, reporting to `watch` as it reads and stopping, with \[42\]
    pub fn scan_watched(path: &Path, cfg: &Config, dir: &Path, watch: Option<Arc<dyn Watch>>) -> Result<Self> {
        use crate::merlin::keystore::{store_bytes, Filing};
        let need = std::fs::metadata(path).map_or(0, |m| store_bytes(m.len()));
        let free = fs4::available_space(dir).unwrap_or(u64::MAX);
        if free < need.saturating_add(cfg.merlin_disk_floor) {
            log::warn!(
                "merlin's key store needs about {:.1} GB and {} has {:.1} GB free, so the file is read a group of keys at a time, which is much slower on a big file; \
                 point TMP at a drive with room to avoid it",
                need as f64 / 1e9,
                dir.display(),
                free as f64 / 1e9
            );
            return Self::scan_with(path, cfg, None, Some(dir), watch.as_ref());
        }
        let filing = Filing::new(dir, cfg.merlin_disk_floor);
        if let Err(e) = &filing {
            log::warn!("merlin's key store could not be made, falling back to reading the file a group at a time: {e}");
        }
        Self::scan_with(path, cfg, filing.ok(), Some(dir), watch.as_ref())
    }

    /// Each channel's CC73/CC75 changes (`Config::merlin_km_envelope`).
    pub fn envelopes(&self) -> std::sync::Arc<Vec<Vec<(u64, u8, u8)>>> {
        self.envelopes.clone()
    }

    /// Each channel's CC72 changes (`Config::merlin_km_release`).
    pub fn releases(&self) -> std::sync::Arc<Vec<Vec<(u64, u8)>>> {
        self.releases.clone()
    }

    /// Frames the song runs, by its last event and its tempo changes.
    pub fn song_frames(&self) -> u64 {
        self.song_frames
    }

    /// The render this feeds was stopped.
    fn stopped(&self) -> bool {
        self.watch.as_ref().is_some_and(|w| w.stopped())
    }

    /// The store's size and the events in it, when there is one.
    pub fn store_size(&self) -> Option<(u64, u64)> {
        self.store.as_ref().map(|s| (s.bytes, s.events))
    }

    fn scan_with(path: &Path, cfg: &Config, filing: Option<crate::merlin::keystore::Filing>, dir: Option<&Path>, watch: Option<&Arc<dyn Watch>>) -> Result<Self> {
        if cfg.edo31 {
            bail!("merlin's key parser does not read 31-EDO files yet");
        }
        if cfg.min_velocity > 1 {
            bail!("merlin's key parser does not skip quiet notes yet (--min-velocity)");
        }
        let t = std::time::Instant::now();
        let header = SmfHeader::read(path)?;
        if header.tracks.is_empty() {
            bail!("{}: no MTrk chunks", path.display());
        }
        let bucket_ticks = match header.division {
            Division::Ppq(ppq) => (ppq as u64 / BUCKETS_PER_QN).max(1),
            Division::Smpte { fps, ticks_per_frame } => (fps as u64 * ticks_per_frame as u64 / BUCKETS_PER_QN).max(1),
        };
        let lens: Vec<u64> = header.tracks.iter().map(|&(_, l)| l).collect();
        if let Some(w) = watch {
            w.begin(lens.iter().sum());
            w.tell(0, 0)?;
        }
        let window = crate::midi::window_share(&lens, crate::midi::READ_BUDGET);
        // [43]
        let held = cfg.merlin_km_ctl_held.max(1) as usize;
        let sink = std::sync::Mutex::new(CtlSink { pitch: cfg.merlin_km_warp, gain: cfg.merlin_km_gain, lfo: cfg.merlin_km_lfo, filter: cfg.merlin_km_filter, porta: cfg.merlin_km_porta, release: cfg.merlin_km_release, envelope: cfg.merlin_km_envelope, ..CtlSink::default() });
        // [44]
        let counted = std::sync::atomic::AtomicU64::new(0);
        let tally = |n: u64, bytes: u64| -> Result<()> {
            let seen = counted.fetch_add(n, std::sync::atomic::Ordering::Relaxed) + n;
            if seen > cfg.merlin_max_notes {
                bail!(
                    "{} has more than {} note-ons, merlin's limit: at least {seen} before it stopped reading, so at least {} over",
                    path.display(),
                    cfg.merlin_max_notes,
                    seen - cfg.merlin_max_notes
                );
            }
            if let Some(w) = watch {
                w.tell(bytes, n)?;
            }
            Ok(())
        };
        let scan: TrackScan = header
            .tracks
            .par_iter()
            .enumerate()
            .try_fold(
                TrackScan::default,
                |mut s, (track, &(off, len))| -> Result<_> {
                    let mut r = TrackReader::open(path, off, len, window)?;
                    let mut filer = filing.as_ref().map(|f| f.track(track as u32));
                    let mut mine = Vec::new();
                    let (mut seq, mut untold) = (0u64, 0u64);
                    let (notes_before, mut off_seen) = (s.notes, false);
                    let (mut quiet, mut told_bytes) = (0u32, 0u64);
                    let told_every = cfg.merlin_told_events.max(1);
                    while let Some(ev) = r.next_event() {
                        let tick = r.tick;
                        let at = Place { tick, track: track as u32, seq };
                        s.events += 1;
                        quiet += 1;
                        if quiet == told_every {
                            quiet = 0;
                            let at = len.saturating_sub(r.unread());
                            tally(std::mem::take(&mut untold), at.saturating_sub(told_bytes))?;
                            told_bytes = at;
                        }
                        if !matches!(ev, Event::Tempo(_)) {
                            s.last_tick = Some(s.last_tick.map_or(tick, |l| l.max(tick)));
                        }
                        if let Event::NoteOn { key, .. } = ev {
                            let b = (tick / bucket_ticks) as usize;
                            if s.counts.len() <= b {
                                s.counts.resize(b + 1, [0; KEYS]);
                            }
                            s.counts[b][key as usize & 127] += 1;
                            s.notes += 1;
                            untold += 1;
                        } else if let Some((ch, ctl)) = ctl_of(&ev) {
                            let b = (tick / bucket_ticks) as usize;
                            if s.ctls.len() <= b {
                                s.ctls.resize(b + 1, 0);
                            }
                            s.ctls[b] = s.ctls[b].saturating_add(1);
                            mine.push(CtlEv { at, ch, ctl });
                            seq += 1;
                            if mine.len() >= CTL_TRACK_BATCH {
                                sink.lock().expect("no scan panics").add(&mut mine, held, dir);
                            }
                        }
                        if let Some(f) = &mut filer {
                            match ev {
                                Event::NoteOn { ch, key, vel } => f.note(key, Ev { tick, seq, ch, vel, count: 1 }),
                                Event::NoteOff { ch, key } => f.note(key, Ev { tick, seq, ch, vel: 0, count: 1 }),
                                _ => {}
                            }
                        }
                        off_seen |= matches!(ev, Event::NoteOff { .. });
                    }
                    if off_seen && s.notes == notes_before {
                        s.offs_only.push(track as u32);
                    }
                    if let Some(f) = filer {
                        f.end();
                    }
                    if !mine.is_empty() {
                        sink.lock().expect("no scan panics").add(&mut mine, held, dir);
                    }
                    tally(untold, len.saturating_sub(told_bytes))?;
                    Ok(s)
                },
            )
            .try_reduce(TrackScan::default, |a, b| Ok(a.merge(b)))?;
        let TrackScan { counts, ctls: ctl_counts, last_tick, mut offs_only, notes, events } = scan;
        offs_only.sort_unstable();
        let CtlSink { held: mut ctls, disk: ctl_disk, count: ctl_count, mut marks, .. } = sink.into_inner().expect("no scan panics");
        // [45]
        ctls.par_sort_unstable_by_key(|c| c.at);
        marks.sort_unstable_by_key(|c| c.at);
        let clock0 = TempoClock::with_timing(header.division, cfg.sample_rate, cfg.tempo_timing);
        let song_frames = last_tick.map_or(0, |t| {
            let mut c = clock0.clone();
            for m in &marks {
                if let Ctl::Tempo(us) = m.ctl {
                    c.set_tempo(m.at.tick, us);
                }
            }
            frame_of(&c, t)
        });
        let mut clock = clock0.clone();
        let mut cuts: Vec<Vec<u64>> = vec![Vec::new(); CHANNELS];
        if marks.iter().any(|c| c.ctl == Ctl::SoundOff) {
            for c in &marks {
                match c.ctl {
                    Ctl::Tempo(us) => clock.set_tempo(c.at.tick, us),
                    Ctl::SoundOff => cuts[c.ch as usize].push(frame_of(&clock, c.at.tick)),
                    _ => {}
                }
            }
        }
        // Each channel's CC72 as it changes, for the tails it lands in.
        let mut releases: Vec<Vec<(u64, u8)>> = vec![Vec::new(); CHANNELS];
        if cfg.merlin_km_release {
            let mut clock = clock0.clone();
            for c in &marks {
                match c.ctl {
                    Ctl::Tempo(us) => clock.set_tempo(c.at.tick, us),
                    Ctl::Chan(Event::Cc { ch, num: 72, val }) => {
                        let r = &mut releases[ch as usize];
                        if r.last().map_or(64, |l| l.1) != val {
                            r.push((frame_of(&clock, c.at.tick), val));
                        }
                    }
                    _ => {}
                }
            }
        }
        // [46]
        let mut envelopes: Vec<Vec<(u64, u8, u8)>> = vec![Vec::new(); CHANNELS];
        if cfg.merlin_km_envelope {
            let mut clock = clock0.clone();
            let mut now = [[64u8; 2]; CHANNELS];
            for c in &marks {
                match c.ctl {
                    Ctl::Tempo(us) => clock.set_tempo(c.at.tick, us),
                    Ctl::Chan(Event::Cc { ch, num: num @ (73 | 75), val }) => {
                        let s = &mut now[ch as usize];
                        let was = *s;
                        s[(num == 75) as usize] = val;
                        if *s != was {
                            envelopes[ch as usize].push((frame_of(&clock, c.at.tick), s[0], s[1]));
                        }
                    }
                    _ => {}
                }
            }
        }
        let glides = if cfg.merlin_km_porta { Glides::scan(path, &header, window, &marks, cfg, watch.map(|w| &**w as &dyn Watch))? } else { Glides::default() };
        Ok(Self {
            path: path.to_path_buf(),
            glides: std::sync::Arc::new(glides),
            releases: std::sync::Arc::new(releases),
            envelopes: std::sync::Arc::new(envelopes),
            header,
            ctls,
            ctl_disk,
            ctl_count,
            ctl_counts,
            cuts: std::sync::Arc::new(cuts),
            marks: if cfg.merlin_km_warp || cfg.merlin_km_gain || cfg.merlin_km_lfo || cfg.merlin_km_filter { marks } else { Vec::new() },
            clock: clock0,
            store: filing.and_then(|f| f.finish()),
            counts,
            bucket_ticks,
            last_tick,
            watch: watch.cloned(),
            song_frames,
            offs_only: std::sync::Arc::new(offs_only),
            notes,
            events,
            secs: t.elapsed().as_secs_f64(),
        })
    }

    /// Count buckets, and controllers kept.
    pub fn sizes(&self) -> (usize, usize) {
        (self.counts.len(), self.ctl_count as usize)
    }

    /// Note-ons on each key.
    pub fn key_notes(&self) -> [u64; KEYS] {
        let mut n = [0u64; KEYS];
        for c in &self.counts {
            for k in 0..KEYS {
                n[k] += c[k] as u64;
            }
        }
        n
    }

    /// Keys in groups of consecutive keys, each holding at most `budget` \[47\]
    pub fn groups(&self, budget: u64) -> Vec<Vec<u8>> {
        let n = self.key_notes();
        let mut out: Vec<Vec<u8>> = Vec::new();
        let mut held = 0u64;
        for (k, &nk) in n.iter().enumerate() {
            if nk == 0 {
                continue;
            }
            match out.last_mut() {
                Some(g) if held + nk <= budget => {
                    g.push(k as u8);
                    held += nk;
                }
                _ => {
                    out.push(vec![k as u8]);
                    held = nk;
                }
            }
        }
        out
    }

    /// Each channel's clock (`Warp`), by the channel state's own reading of \[48\]
    pub fn warps(&self, bank: &Bank, cfg: &Config) -> Vec<std::sync::Arc<Warp>> {
        let mut chans = crate::merlin::keyrec::Channels::new(bank, cfg);
        let mut clock = self.clock.clone();
        let mut out: Vec<Warp> = vec![Warp::default(); CHANNELS];
        let lfos = self.lfos(bank, cfg);
        let mut base: Vec<Vec<(u64, f64)>> = vec![Vec::new(); CHANNELS];
        for c in &self.marks {
            let ch = c.ch;
            let was = chans.bend(ch);
            match c.ctl {
                Ctl::Tempo(us) => {
                    clock.set_tempo(c.at.tick, us);
                    continue;
                }
                Ctl::Reset => chans.reset(ch),
                Ctl::Chan(ev) => chans.apply(bank, &ev),
                _ => continue,
            }
            if chans.bend(ch) != was {
                base[ch as usize].push((frame_of(&clock, c.at.tick), chans.bend(ch) as f64 / crate::fixed::BEND_ONE as f64));
            }
        }
        for (ch, w) in out.iter_mut().enumerate() {
            let Some(lfo) = lfos.get(ch).filter(|l| l.vibrato()) else {
                for &(f, r) in &base[ch] {
                    w.change(f, r);
                }
                continue;
            };
            // [49]
            let (mut b, mut v, mut i, mut now) = (1.0f64, 1.0f64, 0usize, 1.0f64);
            let mut set = |w: &mut Warp, f: u64, r: f64| {
                if r.to_bits() != now.to_bits() {
                    w.change(f, r);
                    now = r;
                }
            };
            for (k, vib, _, s) in lfo.tiles() {
                let at = k * lfo.tile;
                while i < base[ch].len() && base[ch][i].0 < at {
                    b = base[ch][i].1;
                    set(w, base[ch][i].0, b * v);
                    i += 1;
                }
                while i < base[ch].len() && base[ch][i].0 == at {
                    b = base[ch][i].1;
                    i += 1;
                }
                v = if vib > 0.0 { (vib * s / 1200.0).exp2() } else { 1.0 };
                set(w, at, b * v);
            }
            for &(f, r) in &base[ch][i..] {
                set(w, f, r * v);
            }
        }
        out.into_iter().map(std::sync::Arc::new).collect()
    }

    /// Each channel's filter offset along the song, `[cutoff cents, resonance \[50\]
    pub fn filters(&self, bank: &Bank, cfg: &Config) -> Vec<std::sync::Arc<GainCurve>> {
        let mut chans = crate::merlin::keyrec::Channels::new(bank, cfg);
        let mut clock = self.clock.clone();
        let mut out: Vec<GainCurve> = (0..CHANNELS).map(|ch| GainCurve::new(cfg.gate_frames as u64, chans.filter_offset(ch as u8))).collect();
        for c in &self.marks {
            let ch = c.ch;
            let was = chans.filter_offset(ch);
            match c.ctl {
                Ctl::Tempo(us) => {
                    clock.set_tempo(c.at.tick, us);
                    continue;
                }
                Ctl::Reset => chans.reset(ch),
                Ctl::Chan(ev) => chans.apply(bank, &ev),
                _ => continue,
            }
            let now = chans.filter_offset(ch);
            if now.map(f32::to_bits) != was.map(f32::to_bits) {
                out[ch as usize].change(frame_of(&clock, c.at.tick), now);
            }
        }
        out.into_iter().map(std::sync::Arc::new).collect()
    }

    /// Each channel's LFO controls as they change (`Lfo`), when \[51\]
    fn lfos(&self, bank: &Bank, cfg: &Config) -> Vec<Lfo> {
        if !cfg.merlin_km_lfo {
            return Vec::new();
        }
        let mut chans = crate::merlin::keyrec::Channels::new(bank, cfg);
        let mut clock = self.clock.clone();
        let tile = (cfg.gate_frames as u64).max(1);
        // Past the stream's end by what a tail may still ring.
        let end = self.song_frames + 10 * cfg.sample_rate as u64;
        let mut out: Vec<Lfo> = (0..CHANNELS)
            .map(|ch| {
                let (v, t, r) = chans.lfo(ch as u8);
                Lfo { tile, tile_seconds: tile as f64 / cfg.sample_rate as f64, end, at: vec![(0, v, t, r)] }
            })
            .collect();
        for c in &self.marks {
            let ch = c.ch;
            match c.ctl {
                Ctl::Tempo(us) => {
                    clock.set_tempo(c.at.tick, us);
                    continue;
                }
                Ctl::Reset => chans.reset(ch),
                Ctl::Chan(ev) => chans.apply(bank, &ev),
                _ => continue,
            }
            let now = chans.lfo(ch);
            let l = &mut out[ch as usize];
            let last = *l.at.last().expect("a first state");
            if (last.1, last.2, last.3) != now {
                let f = frame_of(&clock, c.at.tick);
                if last.0 == f {
                    *l.at.last_mut().expect("a first state") = (f, now.0, now.1, now.2);
                } else {
                    l.at.push((f, now.0, now.1, now.2));
                }
            }
        }
        out
    }

    /// Each channel's gain along the song (`GainCurve`), by the channel \[52\]
    pub fn gains(&self, bank: &Bank, cfg: &Config) -> Vec<std::sync::Arc<GainCurve>> {
        let mut chans = crate::merlin::keyrec::Channels::new(bank, cfg);
        let mut clock = self.clock.clone();
        let mut out: Vec<GainCurve> = (0..CHANNELS).map(|ch| GainCurve::new(cfg.gate_frames as u64, chans.gain(ch as u8))).collect();
        for c in &self.marks {
            let ch = c.ch;
            let was = chans.gain(ch);
            match c.ctl {
                Ctl::Tempo(us) => {
                    clock.set_tempo(c.at.tick, us);
                    continue;
                }
                Ctl::Reset => chans.reset(ch),
                Ctl::Chan(ev) => chans.apply(bank, &ev),
                _ => continue,
            }
            let now = chans.gain(ch);
            if now.map(f32::to_bits) != was.map(f32::to_bits) {
                out[ch as usize].change(frame_of(&clock, c.at.tick), now);
            }
        }
        for (ch, lfo) in self.lfos(bank, cfg).iter().enumerate() {
            if lfo.tremolo() {
                out[ch].tremolo(lfo);
            }
        }
        out.into_iter().map(std::sync::Arc::new).collect()
    }

    /// A pass's walk along the controllers.
    fn ctl_walk(&self) -> CtlWalk<'_> {
        let runs = self.ctl_disk.iter().flat_map(|d| &d.runs).map(|&(off, left)| CtlRun { off, left, buf: Vec::new(), i: 0 }).collect();
        CtlWalk { mem: &self.ctls, file: self.ctl_disk.as_ref().map(|d| &d.file), runs, bytes: Vec::new(), out: Vec::new() }
    }

    /// Window ends, in ticks, for `keys`: each window as many whole buckets as \[53\]
    fn windows(&self, keys: &[u8], notes: u64) -> Vec<u64> {
        let notes = notes.max(1);
        let mut ends = Vec::new();
        let mut held = 0u64;
        for (b, c) in self.counts.iter().enumerate() {
            let ctls = self.ctl_counts.get(b).map_or(0, |&n| n / CTL_WEIGHT);
            let n: u64 = keys.iter().map(|&k| c[k as usize] as u64).sum::<u64>() + ctls as u64;
            let b0 = b as u64 * self.bucket_ticks;
            if held > 0 && held + n > notes {
                ends.push(b0);
                held = 0;
            }
            if n > notes {
                let parts = n.div_ceil(notes).min(self.bucket_ticks);
                for i in 1..parts {
                    ends.push(b0 + self.bucket_ticks * i / parts);
                }
                ends.push(b0 + self.bucket_ticks);
                continue;
            }
            held += n;
        }
        ends.push(u64::MAX);
        ends
    }
}

/// Paired notes, as the driver pairs them: `count` identical copies on `slot` \[54\]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    pub start: u64,
    pub end: u64,
    pub slot: u32,
    pub vel: u8,
    pub count: u32,
    /// The channel's preset, gain, bend and CC71-75 at the note-on.
    pub preset: u32,
    pub gain_on: [f32; 2],
    pub bend: u32,
    pub sound: [u8; 5],
    /// The channel's gain at the release, which the release tail is fired at.
    pub gain_off: [f32; 2],
    /// Its portamento, `glide_pack`'s, 0 for none (`Glides`).
    pub glide: u16,
    /// CC72 at its release, which its release rate is taken from with \[55\]
    pub release_cc: u8,
    /// Released by a CC120, which stops it rather than releasing it.
    pub cut: bool,
    /// The frame of the first CC120 on its channel after its release, which \[56\]
    pub cut_at: u64,
}

/// Copies of one note-on still sounding, oldest first in their slot's queue.
#[derive(Clone, Copy)]
struct Run {
    start: u64,
    vel: u8,
    count: u32,
    at: crate::merlin::keyrec::Strike,
}

/// Notes ending on one frame of a slot that [`ByTrack`] looks back over for one \[57\]
const SAME_END: usize = 32;

/// No node, in [`ByTrack`]'s lists.
const NIL: u32 = 0;

/// A run in [`ByTrack`], on two lists: its slot's, in strike order both ways, \[58\]
#[derive(Clone, Copy)]
struct Node {
    run: Run,
    track: u32,
    /// Runs struck before it in the pairing, which says whether a sostenuto \[59\]
    seq: u64,
    prev: u32,
    next: u32,
    next_own: u32,
}

/// One track's runs on one slot: the slot and one, or zero for none claimed.
#[derive(Clone, Copy, Default)]
struct Own {
    slot: u32,
    head: u32,
    tail: u32,
}

/// The sounding notes by the track that struck them, for \[60\]
struct ByTrack {
    /// The tracks that only end notes, which end the slot's oldest.
    offs_only: std::sync::Arc<Vec<u32>>,
    /// Entry 0 is `NIL`'s; freed ones are chained through `next`.
    nodes: Vec<Node>,
    free: u32,
    /// Each slot's oldest and newest.
    slots: Vec<[u32; 2]>,
    /// A track's runs by key, `at[key] * tracks + track`, for the first slot \[61\]
    first: Vec<Own>,
    at: [u32; KEYS],
    tracks: usize,
    more: rustc_hash::FxHashMap<(u32, u32), Own>,
    /// Copies let go under a pedal, in the order they were.
    pending: Vec<Vec<Run>>,
    seq: u64,
    /// `seq` when each channel's sostenuto pedal went down.
    caught: Vec<u64>,
    /// Each slot's notes ending on the frame it last released on, held until \[62\]
    out: Vec<Vec<Note>>,
}

impl ByTrack {
    fn new(keys: &[u8], tracks: usize, offs_only: std::sync::Arc<Vec<u32>>) -> Self {
        let mut at = [0u32; KEYS];
        for (i, &k) in keys.iter().enumerate() {
            at[k as usize & 127] = i as u32;
        }
        let rest = Strike { preset: 0, gain: [0.0; 2], bend: 0, sound: [0; 5], glide: 0 };
        let nil = Node { run: Run { start: 0, vel: 0, count: 0, at: rest }, track: 0, seq: 0, prev: NIL, next: NIL, next_own: NIL };
        Self {
            offs_only,
            nodes: vec![nil],
            free: NIL,
            slots: vec![[NIL; 2]; CHANNELS * KEYS],
            first: vec![Own::default(); keys.len() * tracks],
            at,
            tracks,
            more: Default::default(),
            pending: vec![Vec::new(); CHANNELS * KEYS],
            seq: 0,
            caught: vec![0; CHANNELS],
            out: vec![Vec::new(); CHANNELS * KEYS],
        }
    }

    fn own(&mut self, s: usize, track: u32) -> Option<&mut Own> {
        let f = &mut self.first[self.at[s % KEYS] as usize * self.tracks + track as usize];
        match f.slot {
            0 => None,
            x if x as usize == s + 1 => Some(f),
            _ => self.more.get_mut(&(s as u32, track)),
        }
    }

    /// `n` copies struck, joined to the track's last run when they are the \[63\]
    fn strike(&mut self, s: usize, track: u32, run: Run, pedal: bool) -> bool {
        let caught = if pedal { self.caught[s / KEYS] } else { 0 };
        let tail = self.own(s, track).map_or(NIL, |o| o.tail);
        if tail != NIL {
            let t = &mut self.nodes[tail as usize];
            if t.run.start == run.start && t.run.vel == run.vel && t.run.at == run.at && t.seq >= caught {
                if let Some(c) = t.run.count.checked_add(run.count) {
                    t.run.count = c;
                    return false;
                }
            }
        }
        let last = self.slots[s][1];
        let node = Node { run, track, seq: self.seq, prev: last, next: NIL, next_own: NIL };
        self.seq += 1;
        let i = match self.free {
            NIL => {
                self.nodes.push(node);
                (self.nodes.len() - 1) as u32
            }
            i => {
                self.free = self.nodes[i as usize].next;
                self.nodes[i as usize] = node;
                i
            }
        };
        match last {
            NIL => self.slots[s][0] = i,
            l => self.nodes[l as usize].next = i,
        }
        self.slots[s][1] = i;
        if tail != NIL {
            self.nodes[tail as usize].next_own = i;
        }
        match self.own(s, track) {
            Some(o) => {
                if o.head == NIL {
                    o.head = i;
                }
                o.tail = i;
            }
            None => {
                let o = Own { slot: s as u32 + 1, head: i, tail: i };
                let f = &mut self.first[self.at[s % KEYS] as usize * self.tracks + track as usize];
                if f.slot == 0 {
                    *f = o;
                } else {
                    self.more.insert((s as u32, track), o);
                }
            }
        }
        true
    }

    /// The run a note-off of `track` ends first, `NIL` for none.
    fn next(&mut self, s: usize, track: u32) -> u32 {
        if !self.offs_only.is_empty() && self.offs_only.binary_search(&track).is_ok() {
            return self.slots[s][0];
        }
        self.own(s, track).map_or(NIL, |o| o.head)
    }

    /// Up to `n` copies of run `i`, the oldest of its track's on `s` -- a \[64\]
    fn take(&mut self, s: usize, i: u32, n: u32) -> (Run, bool) {
        let node = &mut self.nodes[i as usize];
        let k = n.min(node.run.count);
        let run = Run { count: k, ..node.run };
        node.run.count -= k;
        if node.run.count > 0 {
            return (run, false);
        }
        let Node { track, prev, next, next_own, .. } = *node;
        node.next = self.free;
        self.free = i;
        match prev {
            NIL => self.slots[s][0] = next,
            p => self.nodes[p as usize].next = next,
        }
        match next {
            NIL => self.slots[s][1] = prev,
            x => self.nodes[x as usize].prev = prev,
        }
        let o = self.own(s, track).expect("a sounding run's track has its queue");
        debug_assert_eq!(o.head, i);
        o.head = next_own;
        if next_own == NIL {
            o.tail = NIL;
        }
        (run, true)
    }

    /// The notes on `s` struck before `seq` are let go under a pedal: how many \[65\]
    fn hold_before(&mut self, s: usize, seq: u64) -> usize {
        let mut n = 0;
        while self.slots[s][0] != NIL && self.nodes[self.slots[s][0] as usize].seq < seq {
            let run = self.take(s, self.slots[s][0], u32::MAX).0;
            self.pending[s].push(run);
            n += 1;
        }
        n
    }

    /// Everything `s` holds, what a pedal kept first, then the rest as struck; \[66\]
    fn take_all(&mut self, s: usize) -> (Vec<Run>, usize) {
        let mut out = std::mem::take(&mut self.pending[s]);
        let held = out.len();
        while self.slots[s][0] != NIL {
            out.push(self.take(s, self.slots[s][0], u32::MAX).0);
        }
        let n = out.len() - held;
        (out, n)
    }

    /// The earliest start on `s` still to be released.
    fn earliest(&self, s: usize) -> u64 {
        let open = match self.slots[s][0] {
            NIL => u64::MAX,
            i => self.nodes[i as usize].run.start,
        };
        self.pending[s].iter().fold(open, |f, r| f.min(r.start))
    }
}

/// The driver's `GateTable`, for one group's keys, with each slot's sounding \[67\]
struct Pairing {
    keys: Vec<u8>,
    /// Every channel's state, as records read it.
    chans: crate::merlin::keyrec::Channels,
    on: Vec<u32>,
    off: Vec<u32>,
    pending: Vec<u32>,
    sost_held: Vec<u32>,
    sustain: [bool; CHANNELS],
    sostenuto: [bool; CHANNELS],
    open: Vec<VecDeque<Run>>,
    /// Runs held across all slots, and the most at once.
    live: usize,
    peak_live: usize,
    /// Each slot's last release, held until the next one differs, so copies \[68\]
    out: Vec<Option<Note>>,
    /// Notes handed to the sink, and the copies they stand for.
    runs: u64,
    copies: u64,
    note_ons: u64,
    /// Notes released since the caller last took them.
    emitted: Vec<Note>,
    /// Each channel's CC120 frames, and how many of them the stream has passed.
    cuts: std::sync::Arc<Vec<Vec<u64>>>,
    cuts_seen: [u32; CHANNELS],
    /// The file's gliding note-ons, and each slot's note-ons so far at the \[69\]
    glides: std::sync::Arc<Glides>,
    occ: rustc_hash::FxHashMap<usize, (Place, u32)>,
    by_track: Option<ByTrack>,
}

impl Pairing {
    fn new(keys: Vec<u8>, chans: crate::merlin::keyrec::Channels, cuts: std::sync::Arc<Vec<Vec<u64>>>, glides: std::sync::Arc<Glides>) -> Self {
        let slots = CHANNELS * KEYS;
        Self {
            keys,
            chans,
            on: vec![0; slots],
            off: vec![0; slots],
            pending: vec![0; slots],
            sost_held: vec![0; slots],
            sustain: [false; CHANNELS],
            sostenuto: [false; CHANNELS],
            open: (0..slots).map(|_| VecDeque::new()).collect(),
            live: 0,
            peak_live: 0,
            out: vec![None; slots],
            runs: 0,
            copies: 0,
            note_ons: 0,
            emitted: Vec::new(),
            cuts,
            cuts_seen: [0; CHANNELS],
            glides,
            occ: Default::default(),
            by_track: None,
        }
    }

    fn slot(ch: u8, key: u8) -> usize {
        ch as usize * KEYS + (key as usize & 127)
    }

    fn note_on(&mut self, ch: u8, key: u8, vel: u8, frame: u64, n: u32, place: Place) {
        let s = Self::slot(ch, key);
        self.on[s] = self.on[s].wrapping_add(n);
        self.note_ons += n as u64;
        let at = self.chans.strike(ch);
        if self.glides.is_empty() {
            self.open_run(s, frame, vel, n, at, place.track);
            return;
        }
        // [70]
        let o = match self.occ.get(&s) {
            Some(&(p, c)) if p == place => c,
            _ => 0,
        };
        self.occ.insert(s, (place, o + n));
        let mut i = 0;
        while i < n {
            let g = self.glides.get(place, s as u16, o + i);
            let mut j = i + 1;
            while j < n && self.glides.get(place, s as u16, o + j) == g {
                j += 1;
            }
            self.open_run(s, frame, vel, j - i, Strike { glide: g, ..at }, place.track);
            i = j;
        }
    }

    fn open_run(&mut self, s: usize, frame: u64, vel: u8, n: u32, at: Strike, track: u32) {
        if let Some(b) = &mut self.by_track {
            if b.strike(s, track, Run { start: frame, vel, count: n, at }, self.sostenuto[s / KEYS]) {
                self.live += 1;
                self.peak_live = self.peak_live.max(self.live);
            }
            return;
        }
        let same = |r: &Run| r.start == frame && r.vel == vel && r.at == at;
        let q = &mut self.open[s];
        match q.back_mut() {
            Some(r) if same(r) && r.count.checked_add(n).is_some() => r.count += n,
            _ => {
                q.push_back(Run { start: frame, vel, count: n, at });
                self.live += 1;
                self.peak_live = self.peak_live.max(self.live);
            }
        }
    }

    /// `GateTable::publish_off`: the next `n` sounding copies of `s` end at \[71\]
    fn publish(&mut self, s: usize, frame: u64, n: u32) {
        self.publish_as(s, frame, n, false)
    }

    /// `publish`, saying whether a CC120 is what ends them.
    fn publish_as(&mut self, s: usize, frame: u64, mut n: u32, cut: bool) {
        self.off[s] = self.off[s].wrapping_add(n);
        while n > 0 {
            let Some(r) = self.open[s].front_mut() else { break };
            let run = Run { count: n.min(r.count), ..*r };
            r.count -= run.count;
            n -= run.count;
            if r.count == 0 {
                self.open[s].pop_front();
                self.live -= 1;
            }
            self.let_go(s, run, frame, cut);
        }
    }

    /// `run`'s copies end at `frame`.
    fn let_go(&mut self, s: usize, r: Run, frame: u64, cut: bool) {
        let c = s / KEYS;
        let gain_off = self.chans.gain(c as u8);
        let cut_at = if cut { u64::MAX } else { self.cuts[c].get(self.cuts_seen[c] as usize).copied().unwrap_or(u64::MAX) };
        let note = Note { start: r.start, end: frame.max(r.start), slot: s as u32, vel: r.vel, count: r.count, preset: r.at.preset, gain_on: r.at.gain, bend: r.at.bend, sound: r.at.sound, gain_off, glide: r.at.glide, release_cc: self.chans.sound(c as u8)[1], cut, cut_at };
        self.copies += r.count as u64;
        if let Some(b) = &mut self.by_track {
            let out = &mut b.out[s];
            if out.last().is_some_and(|o| o.end != note.end) {
                self.runs += out.len() as u64;
                self.emitted.append(out);
            }
            let same = |o: &&mut Note| Note { count: o.count, ..note } == **o && o.count.checked_add(r.count).is_some();
            match out.iter_mut().rev().take(SAME_END).find(same) {
                Some(o) => o.count += r.count,
                None => out.push(note),
            }
            return;
        }
        // [72]
        match &mut self.out[s] {
            Some(o) if Note { count: o.count, ..note } == *o && o.count.checked_add(r.count).is_some() => o.count += r.count,
            o => {
                if let Some(prev) = o.replace(note) {
                    self.emitted.push(prev);
                    self.runs += 1;
                }
            }
        }
    }

    /// `n` note-offs of `track` on slot `s`, paired by track.
    fn note_offs_by_track(&mut self, s: usize, frame: u64, mut n: u32, track: u32) {
        let c = s / KEYS;
        while n > 0 {
            let b = self.by_track.as_mut().expect("paired by track");
            let i = b.next(s, track);
            if i == NIL {
                return;
            }
            let held = self.sustain[c] || self.sostenuto[c] && b.nodes[i as usize].seq < b.caught[c];
            let (run, last) = b.take(s, i, n);
            n -= run.count;
            self.live -= last as usize;
            if held {
                b.pending[s].push(run);
                continue;
            }
            self.let_go(s, run, frame, false);
        }
    }

    /// Everything on `s` ends at `frame`, paired by track.
    fn end_all_by_track(&mut self, s: usize, frame: u64, cut: bool) {
        let (runs, open) = self.by_track.as_mut().expect("paired by track").take_all(s);
        self.live -= open;
        for r in runs {
            self.let_go(s, r, frame, cut);
        }
    }

    fn note_off(&mut self, ch: u8, key: u8, frame: u64) {
        let s = Self::slot(ch, key);
        let c = ch as usize;
        if self.off[s].wrapping_add(self.pending[s]) == self.on[s] {
            return;
        }
        let caught = self.sostenuto[c] && self.sost_held[s] > 0;
        if caught {
            self.sost_held[s] -= 1;
        }
        if caught || self.sustain[c] {
            self.pending[s] += 1;
        } else {
            self.publish(s, frame, 1);
        }
    }

    /// `n` of `note_off` at once. Identical note-offs reach here folded, and \[73\]
    fn note_offs(&mut self, ch: u8, key: u8, frame: u64, n: u32, track: u32) {
        let c = ch as usize;
        if self.by_track.is_some() {
            return self.note_offs_by_track(Self::slot(ch, key), frame, n, track);
        }
        if self.sustain[c] || self.sostenuto[c] {
            for _ in 0..n {
                self.note_off(ch, key, frame);
            }
            return;
        }
        let s = Self::slot(ch, key);
        let k = n.min(self.on[s].wrapping_sub(self.off[s]));
        if k != 0 {
            self.publish(s, frame, k);
        }
    }

    fn set_sustain(&mut self, ch: u8, down: bool, frame: u64) {
        let c = ch as usize;
        if down == self.sustain[c] {
            return;
        }
        self.sustain[c] = down;
        if down || self.sostenuto[c] {
            return;
        }
        self.flush_pending(ch, frame);
    }

    fn set_sostenuto(&mut self, ch: u8, down: bool, frame: u64) {
        let c = ch as usize;
        if down == self.sostenuto[c] {
            return;
        }
        self.sostenuto[c] = down;
        if let (true, Some(b)) = (down, &mut self.by_track) {
            b.caught[c] = b.seq;
            return;
        }
        if down {
            for &k in &self.keys {
                let s = Self::slot(ch, k);
                self.sost_held[s] = self.on[s].wrapping_sub(self.off[s]).wrapping_sub(self.pending[s]);
            }
            return;
        }
        for &k in &self.keys {
            self.sost_held[Self::slot(ch, k)] = 0;
        }
        if self.sustain[c] {
            return;
        }
        self.flush_pending(ch, frame);
    }

    fn flush_pending(&mut self, ch: u8, frame: u64) {
        for i in 0..self.keys.len() {
            let s = Self::slot(ch, self.keys[i]);
            if let Some(b) = &mut self.by_track {
                for r in std::mem::take(&mut b.pending[s]) {
                    self.let_go(s, r, frame, false);
                }
                continue;
            }
            let n = self.pending[s];
            if n != 0 {
                self.pending[s] = 0;
                self.publish(s, frame, n);
            }
        }
    }

    fn all_notes_off(&mut self, ch: u8, frame: u64) {
        let c = ch as usize;
        for i in 0..self.keys.len() {
            let s = Self::slot(ch, self.keys[i]);
            if let Some(b) = &mut self.by_track {
                // [74]
                let before = match (self.sustain[c], self.sostenuto[c]) {
                    (true, _) => u64::MAX,
                    (_, true) => b.caught[c],
                    _ => 0,
                };
                self.live -= b.hold_before(s, before);
                if !self.sustain[c] {
                    let held = std::mem::take(&mut b.pending[s]);
                    self.end_all_by_track(s, frame, false);
                    self.by_track.as_mut().expect("paired by track").pending[s] = held;
                }
                continue;
            }
            let sounding = self.on[s].wrapping_sub(self.off[s]);
            let held = if self.sustain[c] { sounding } else { self.pending[s] + self.sost_held[s] };
            if sounding != held {
                self.publish(s, frame, sounding - held);
            }
            self.pending[s] = held;
            self.sost_held[s] = 0;
        }
    }

    /// CC120 when `cut`; the end of the file, which releases, when not.
    fn all_sound_off(&mut self, ch: u8, frame: u64, cut: bool) {
        for i in 0..self.keys.len() {
            let s = Self::slot(ch, self.keys[i]);
            if self.by_track.is_some() {
                self.end_all_by_track(s, frame, cut);
                continue;
            }
            let n = self.on[s].wrapping_sub(self.off[s]);
            if n != 0 {
                self.publish_as(s, frame, n, cut);
            }
            self.pending[s] = 0;
            self.sost_held[s] = 0;
        }
    }

    fn reset_controllers(&mut self, ch: u8, frame: u64) {
        self.set_sostenuto(ch, false, frame);
        self.set_sustain(ch, false, frame);
    }

    /// The earliest start of a note still sounding.
    fn earliest_held(&self) -> u64 {
        let mut f = u64::MAX;
        for &k in &self.keys {
            for ch in 0..CHANNELS {
                if let Some(b) = &self.by_track {
                    f = f.min(b.earliest(Self::slot(ch as u8, k)));
                    continue;
                }
                if let Some(r) = self.open[Self::slot(ch as u8, k)].front() {
                    f = f.min(r.start);
                }
            }
        }
        f
    }

    /// Hand the sink every release still held, in slot order.
    fn flush_out(&mut self) {
        let mut keys = self.keys.clone();
        keys.sort_unstable();
        for ch in 0..CHANNELS {
            for &k in &keys {
                if let Some(b) = &mut self.by_track {
                    let out = &mut b.out[Self::slot(ch as u8, k)];
                    self.runs += out.len() as u64;
                    self.emitted.append(out);
                    continue;
                }
                if let Some(n) = self.out[Self::slot(ch as u8, k)].take() {
                    self.emitted.push(n);
                    self.runs += 1;
                }
            }
        }
    }
}

/// How a group pass is cut.
#[derive(Clone, Copy, Debug)]
pub struct ExtractOpts {
    /// About how many of the group's note-ons one window of ticks holds.
    pub window_notes: u64,
}

impl Default for ExtractOpts {
    fn default() -> Self {
        // [75]
        Self { window_notes: 1 << 18 }
    }
}

/// What a group pass did.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExtractStats {
    pub windows: usize,
    pub note_ons: u64,
    /// Notes handed to the sink, and the copies they stand for.
    pub runs: u64,
    pub copies: u64,
    /// Note-ons in the largest window, and runs sounding at once.
    pub peak_window: usize,
    pub peak_live: usize,
    /// The tracks read into their buffers, then each pairing's window merged \[76\]
    pub read_secs: f64,
    pub pair_secs: f64,
    /// Within those, summed over the pairings: keys read from the store, the \[77\]
    pub load_secs: f64,
    pub merge_secs: f64,
    pub match_secs: f64,
    pub sink_secs: f64,
    pub after_secs: f64,
    /// What the group's notes asked of the channel state that records do \[78\]
    pub unsupported: u32,
    /// The frame everything still held is released at, the start of the \[79\]
    pub eof: Option<u64>,
}

/// A note event of the group, in its place.
#[derive(Clone, Copy)]
struct NoteEv {
    at: Place,
    ch: u8,
    key: u8,
    /// Zero for a note-off.
    vel: u8,
    /// Identical note events read back to back in one track on one tick, \[80\]
    count: u32,
}

/// One track's stream of one key in a group pass, holding the event it read \[81\]
struct FiledKey {
    cursor: crate::merlin::keystore::Cursor,
    /// The pairing it feeds.
    sub: u8,
    held: Option<NoteEv>,
}

impl FiledKey {
    /// Its events of the window ending at tick `end`, into `buf`.
    fn take(&mut self, end: u64, track: u32, bytes: &[u8], buf: &mut Vec<NoteEv>) {
        loop {
            let e = match self.held.take() {
                Some(e) => e,
                None => match self.cursor.next_event(bytes) {
                    Some(e) => NoteEv { at: Place { tick: e.tick, track, seq: e.seq }, ch: e.ch, key: self.cursor.key, vel: e.vel, count: e.count },
                    None => return,
                },
            };
            if e.at.tick >= end {
                self.held = Some(e);
                return;
            }
            buf.push(e);
        }
    }
}

/// One track's reader in a group pass, holding the event it read past the \[82\]
struct TrackPass {
    reader: TrackReader,
    held: Option<(u64, Event)>,
    seq: u64,
    track: u32,
}

/// A run of neighbouring tracks, read by one worker into one buffer per \[83\]
struct Worker {
    tracks: Vec<TrackPass>,
    /// With a store, what stands for `tracks`: each track's keys.
    filed: Vec<(u32, Vec<FiledKey>)>,
    /// Whether the last event in each buffer may take more copies.
    fold_ok: Vec<bool>,
}

impl Worker {
    /// Its tracks' events of the window ending at tick `end`, the group's \[84\]
    fn fill(&mut self, end: u64, sub_of: &[u8; KEYS], buf: &mut [Vec<NoteEv>], bytes: &[u8], shared: &[bool], (watch, tell_every): (Option<&dyn Watch>, u64)) -> bool {
        if watch.is_some_and(|w| w.stopped()) {
            return false;
        }
        for b in buf.iter_mut() {
            b.clear();
        }
        let mut mark = vec![0usize; buf.len()];
        for (track, keys) in &mut self.filed {
            for (m, b) in mark.iter_mut().zip(buf.iter()) {
                *m = b.len();
            }
            for k in keys.iter_mut() {
                k.take(end, *track, bytes, &mut buf[k.sub as usize]);
            }
            for ((b, &m), _) in buf.iter_mut().zip(&mark).zip(shared).filter(|(_, &s)| s) {
                b[m..].sort_by_key(|e| e.at);
            }
        }
        let keep: [bool; 128] = std::array::from_fn(|k| sub_of[k] != NONE);
        // [85]
        let mut scanned = 0u64;
        for tp in &mut self.tracks {
            self.fold_ok.fill(false);
            loop {
                // [86]
                if tp.held.is_none() {
                    scanned += tp.reader.skip_unkept(end, &keep);
                    if scanned >= tell_every {
                        if let Some(w) = watch {
                            w.extracted();
                            if w.stopped() {
                                return false;
                            }
                        }
                        scanned = 0;
                    }
                }
                let (tick, ev) = match tp.held.take() {
                    Some(h) => h,
                    None => match tp.reader.next_event() {
                        Some(ev) => {
                            scanned += 1;
                            (tp.reader.tick, ev)
                        }
                        None => break,
                    },
                };
                if tick >= end {
                    tp.held = Some((tick, ev));
                    break;
                }
                let at = Place { tick, track: tp.track, seq: tp.seq };
                let (ch, key, vel) = match ev {
                    Event::NoteOn { ch, key, vel } => (ch, key, vel),
                    Event::NoteOff { ch, key } => (ch, key, 0),
                    _ => {
                        if ctl_of(&ev).is_some() {
                            tp.seq += 1;
                            self.fold_ok.fill(false);
                        }
                        continue;
                    }
                };
                let sub = sub_of[key as usize & 127];
                if sub == NONE {
                    continue;
                }
                // [87]
                let (buf, ok) = (&mut buf[sub as usize], &mut self.fold_ok[sub as usize]);
                if let Some(last) = buf.last_mut().filter(|l| *ok && l.at.tick == tick && l.at.track == tp.track && l.ch == ch && l.key == key && l.vel == vel && l.count < u32::MAX) {
                    last.count += 1;
                    continue;
                }
                buf.push(NoteEv { at, ch, key, vel, count: 1 });
                *ok = true;
            }
        }
        true
    }
}

/// The workers' buffers for pairing `sub` merged into `out` in stream order: \[88\]
fn merge_by_tick(bufs: &[Vec<Vec<NoteEv>>], sub: usize, window: (u64, u64), out: &mut Vec<NoteEv>, bins: &mut Vec<u32>) {
    let n: usize = bufs.iter().map(|w| w[sub].len()).sum();
    let Some(&first) = bufs.iter().flat_map(|w| w[sub].first()).next() else {
        out.clear();
        return;
    };
    let all = || bufs.iter().flat_map(|w| w[sub].iter());
    let limit = (n as u64 * 4).max(1 << 16);
    // [89]
    let (lo, range) = if window.1 != u64::MAX && window.1 - window.0 <= limit {
        (window.0, window.1 - window.0)
    } else {
        let (lo, hi) = all().fold((u64::MAX, 0), |(l, h), e| (l.min(e.at.tick), h.max(e.at.tick)));
        (lo, hi - lo + 1)
    };
    if range > limit || n >= u32::MAX as usize {
        out.clear();
        out.extend(all().copied());
        out.sort_by_key(|e| e.at.tick);
        return;
    }
    bins.clear();
    bins.resize(range as usize + 1, 0);
    for w in bufs {
        for e in &w[sub] {
            bins[(e.at.tick - lo) as usize + 1] += 1;
        }
    }
    for i in 1..bins.len() {
        bins[i] += bins[i - 1];
    }
    out.resize(n, first);
    for w in bufs {
        for e in &w[sub] {
            let b = &mut bins[(e.at.tick - lo) as usize];
            out[*b as usize] = *e;
            *b += 1;
        }
    }
}

/// One pass over the file for `keys`: their notes paired and handed to `sink` \[90\]
pub fn extract(pre: &Prepass, cfg: &Config, bank: &Bank, keys: &[u8], opts: ExtractOpts, mut sink: impl FnMut(Note)) -> Result<ExtractStats> {
    let (st, _) = extract_core::<(), fn(&mut (), Note)>(pre, cfg, bank, keys, opts, None, None, &mut sink)?;
    Ok(st)
}

/// Each pairing's keys and its sink.
pub type Pairings<S> = Vec<(Vec<u8>, S)>;

/// What makes a pairing's sink, and what hands it a note.
type PerPairing<'a, S, F> = (&'a dyn Fn(&[u8]) -> S, &'a F);

/// What [`extract_par`] calls after each window but the last, with the sinks \[91\]
pub type AfterWindow<'a, S> = &'a mut dyn FnMut(&mut [Option<S>], u64) -> bool;

/// [`extract`] with a sink per pairing, each fed on a worker as its pairing \[92\]
#[allow(clippy::too_many_arguments)]
pub fn extract_par<S: Send, F: Fn(&mut S, Note) + Sync>(
    pre: &Prepass,
    cfg: &Config,
    bank: &Bank,
    keys: &[u8],
    opts: ExtractOpts,
    make: impl Fn(&[u8]) -> S,
    note: F,
    after: Option<AfterWindow<'_, S>>,
) -> Result<(ExtractStats, Pairings<S>)> {
    extract_core(pre, cfg, bank, keys, opts, Some((&make as &dyn Fn(&[u8]) -> S, &note)), after, &mut |_| {})
}

#[allow(clippy::too_many_arguments)]
fn extract_core<S: Send, F: Fn(&mut S, Note) + Sync>(
    pre: &Prepass,
    cfg: &Config,
    bank: &Bank,
    keys: &[u8],
    opts: ExtractOpts,
    par: Option<PerPairing<'_, S, F>>,
    mut after: Option<AfterWindow<'_, S>>,
    sink: &mut dyn FnMut(Note),
) -> Result<(ExtractStats, Pairings<S>)> {
    let mut st = ExtractStats::default();
    // [93]
    let counts = pre.key_notes();
    let mut order: Vec<u8> = keys.to_vec();
    order.sort_by_key(|&k| (std::cmp::Reverse(counts[k as usize & 127]), k));
    order.dedup();
    let subs_n = rayon::current_num_threads().clamp(1, order.len().max(1));
    let mut sub_keys: Vec<Vec<u8>> = vec![Vec::new(); subs_n];
    let mut load = vec![0u64; subs_n];
    let mut sub_of = [NONE; KEYS];
    for &k in &order {
        let i = (0..subs_n).min_by_key(|&i| (load[i], i)).expect("one at least");
        load[i] += counts[k as usize & 127];
        sub_keys[i].push(k & 127);
        sub_of[k as usize & 127] = i as u8;
    }
    // [94]
    let runs = (rayon::current_num_threads() * 4).max(1) as u64;
    let mut workers: Vec<Worker> = Vec::new();
    let mut acc = 0u64;
    let mut bytes: Vec<u8> = Vec::new();
    let shared: Vec<bool> = sub_keys.iter().map(|k| k.len() > 1).collect();
    if let Some(store) = &pre.store {
        let t = std::time::Instant::now();
        let loaded = store.load(&order)?;
        st.load_secs += t.elapsed().as_secs_f64();
        st.read_secs += t.elapsed().as_secs_f64();
        bytes = loaded.bytes;
        // Runs of neighbouring tracks again, by what each has of these keys.
        let total = loaded.tracks.iter().map(|t| t.1.len() as u64).sum::<u64>();
        for (track, keys) in loaded.tracks {
            if workers.is_empty() || acc >= total.div_ceil(runs) {
                workers.push(Worker { tracks: Vec::new(), filed: Vec::new(), fold_ok: Vec::new() });
                acc = 0;
            }
            acc += keys.len() as u64;
            let keys = keys.into_iter().map(|cursor| FiledKey { sub: sub_of[cursor.key as usize & 127], cursor, held: None }).collect();
            workers.last_mut().expect("pushed").filed.push((track, keys));
        }
    } else {
        let total: u64 = pre.header.tracks.iter().map(|&(_, l)| l).sum();
        let lens: Vec<u64> = pre.header.tracks.iter().map(|&(_, l)| l).collect();
        let window = crate::midi::window_share(&lens, EXTRACT_READ_BUDGET);
        let opened: Vec<TrackPass> = pre
            .header
            .tracks
            .par_iter()
            .enumerate()
            .map(|(t, &(off, len))| Ok(TrackPass { reader: TrackReader::open(&pre.path, off, len, window)?, held: None, seq: 0, track: t as u32 }))
            .collect::<Result<_>>()?;
        for (tp, &(_, len)) in opened.into_iter().zip(&pre.header.tracks) {
            if workers.is_empty() || acc >= total.div_ceil(runs) {
                workers.push(Worker { tracks: Vec::new(), filed: Vec::new(), fold_ok: vec![false; subs_n] });
                acc = 0;
            }
            acc += len;
            workers.last_mut().expect("pushed").tracks.push(tp);
        }
    }
    let clock0 = TempoClock::with_timing(pre.header.division, cfg.sample_rate, cfg.tempo_timing);
    let chans = crate::merlin::keyrec::Channels::new(bank, cfg);
    let mut states: Vec<Option<S>> = sub_keys.iter().map(|k| par.map(|(make, _)| make(k))).collect();
    let mut subs: Vec<(Pairing, TempoClock)> = sub_keys
        .into_iter()
        .map(|k| {
            let by_track = cfg.merlin_km_track_pairing.then(|| ByTrack::new(&k, pre.header.tracks.len(), pre.offs_only.clone()));
            (Pairing { by_track, ..Pairing::new(k, chans.clone(), pre.cuts.clone(), pre.glides.clone()) }, clock0.clone())
        })
        .collect();
    let ends = pre.windows(keys, opts.window_notes);
    let note = par.map(|(_, f)| f);
    let spent = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
    let clocked = |i: usize, t: std::time::Instant| {
        spent[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    };
    let mut walk = pre.ctl_walk();
    // [95]
    let (filled_tx, filled_rx) = std::sync::mpsc::sync_channel::<ReadBufs>(STAGE_AHEAD);
    let (merged_tx, merged_rx) = std::sync::mpsc::sync_channel::<MergeBufs>(STAGE_AHEAD);
    let (paired_tx, paired_rx) = std::sync::mpsc::sync_channel::<(Vec<Vec<Note>>, Option<u64>)>(STAGE_AHEAD);
    let (read_back, read_free) = std::sync::mpsc::channel::<ReadBufs>();
    let (merge_back, merge_free) = std::sync::mpsc::channel::<MergeBufs>();
    let (note_back, note_free) = std::sync::mpsc::channel::<Vec<Vec<Note>>>();
    for _ in 0..STAGE_AHEAD + 2 {
        let _ = read_back.send(vec![vec![Vec::new(); subs_n]; workers.len()]);
        let _ = merge_back.send((0..subs_n).map(|_| (Vec::new(), Vec::new())).collect());
        let _ = note_back.send(vec![Vec::new(); subs_n]);
    }
    let flush = after.is_some();
    let (ends, sub_of, bytes, shared, clocked) = (&ends, &sub_of, &bytes, &shared, &clocked);
    let (running, run_workers) = (&mut subs, &mut workers);
    let (read_secs, peak_window, pair_secs, after_secs) = std::thread::scope(|scope| -> Result<(f64, usize, f64, f64)> {
        // [96]
        let reading = scope.spawn(move || {
            let mut secs = 0.0;
            for &end in ends {
                let Ok(mut b) = read_free.recv() else { break };
                let t = std::time::Instant::now();
                let watch = pre.watch.as_deref();
                let every = u64::from(cfg.merlin_told_events.max(1));
                let whole = run_workers.par_iter_mut().zip(b.par_iter_mut()).all(|(w, b)| w.fill(end, sub_of, b, bytes, shared, (watch, every)));
                if !whole {
                    return None;
                }
                if let Some(w) = watch {
                    w.extracted();
                }
                secs += t.elapsed().as_secs_f64();
                if filled_tx.send(b).is_err() {
                    break;
                }
            }
            Some(secs)
        });
        let merging = scope.spawn(move || {
            let mut peak = 0;
            for (w, &end) in ends.iter().enumerate() {
                let (Ok(b), Ok(mut m)) = (filled_rx.recv(), merge_free.recv()) else { break };
                let start = if w == 0 { 0 } else { ends[w - 1] };
                let t = std::time::Instant::now();
                m.par_iter_mut().enumerate().for_each(|(i, (notes, bins))| merge_by_tick(&b, i, (start, end), notes, bins));
                clocked(0, t);
                peak = peak.max(m.iter().map(|n| n.0.len()).sum());
                let _ = read_back.send(b);
                if merged_tx.send(m).is_err() {
                    break;
                }
            }
            peak
        });
        let pairing = scope.spawn(move || -> Result<f64> {
            let mut secs = 0.0;
            for (w, &end) in ends.iter().enumerate() {
                let (Ok(m), Ok(mut notes)) = (merged_rx.recv(), note_free.recv()) else { break };
                let ctls = walk.window(end)?;
                let t = std::time::Instant::now();
                running.par_iter_mut().zip(m.par_iter()).for_each(|((pair, clock), (notes, _))| pair_window(bank, pair, clock, ctls, notes));
                // [97]
                let mut frontier = None;
                if flush && w + 1 < ends.len() {
                    running.iter_mut().for_each(|(pair, _)| pair.flush_out());
                    frontier = Some(running.iter().map(|(pair, _)| pair.earliest_held()).min().unwrap_or(u64::MAX).min(frame_of(&running[0].1, end)));
                }
                for (to, (pair, _)) in notes.iter_mut().zip(running.iter_mut()) {
                    std::mem::swap(to, &mut pair.emitted);
                }
                clocked(1, t);
                secs += t.elapsed().as_secs_f64();
                let _ = merge_back.send(m);
                if paired_tx.send((notes, frontier)).is_err() {
                    break;
                }
            }
            Ok(secs)
        });
        // Here, on the caller's thread: `sink` and `after` need not be `Send`.
        let mut after_secs = 0.0;
        let mut stopped = false;
        for (mut notes, frontier) in paired_rx.iter() {
            if pre.stopped() {
                stopped = true;
                break;
            }
            let t = std::time::Instant::now();
            match note {
                Some(f) => states.par_iter_mut().zip(notes.par_iter_mut()).for_each(|(state, notes)| {
                    if let Some(s) = state.as_mut() {
                        notes.drain(..).for_each(|n| f(s, n));
                    }
                }),
                None => notes.iter_mut().flat_map(|notes| notes.drain(..)).for_each(&mut *sink),
            }
            clocked(2, t);
            let _ = note_back.send(notes);
            if let (Some(f), Some(at)) = (after.as_mut(), frontier) {
                let t = std::time::Instant::now();
                if !f(&mut states, at) {
                    stopped = true;
                    break;
                }
                after_secs += t.elapsed().as_secs_f64();
            }
        }
        // The queues closing is what tells the stages to stop.
        drop(paired_rx);
        drop(note_back);
        if stopped {
            if pre.stopped() {
                return Err(crate::merlin::progress::Cancelled.into());
            }
            bail!("stopped");
        }
        // A stop inside the last window leaves nothing after it to notice.
        let Some(read_secs) = reading.join().expect("no stage panics") else {
            return Err(crate::merlin::progress::Cancelled.into());
        };
        let pair_secs = pairing.join().expect("no stage panics")?;
        Ok((read_secs, merging.join().expect("no stage panics"), pair_secs, after_secs))
    })?;
    st.windows = ends.len();
    st.read_secs += read_secs;
    st.peak_window = peak_window;
    st.pair_secs = pair_secs;
    st.after_secs = after_secs;
    [st.merge_secs, st.match_secs, st.sink_secs] = spent.map(|n| n.into_inner() as f64 / 1e9);
    // [98]
    let eof = match pre.last_tick {
        Some(t) => frame_of(&subs[0].1, t) / cfg.block_frames as u64 * cfg.block_frames as u64,
        None => 0,
    };
    st.eof = pre.last_tick.map(|_| eof);
    for ((pair, _), state) in subs.iter_mut().zip(states.iter_mut()) {
        for ch in 0..CHANNELS {
            pair.all_sound_off(ch as u8, eof, false);
        }
        pair.flush_out();
        for n in pair.emitted.drain(..) {
            match (note, state.as_mut()) {
                (Some(f), Some(s)) => f(s, n),
                _ => sink(n),
            }
        }
        st.peak_live += pair.peak_live;
        st.runs += pair.runs;
        st.copies += pair.copies;
        st.note_ons += pair.note_ons;
        st.unsupported |= pair.chans.flags;
    }
    let out = subs.into_iter().zip(states).filter_map(|((pair, _), s)| s.map(|s| (pair.keys, s))).collect();
    Ok((st, out))
}

/// A frame from the clock, as the driver takes it.
fn frame_of(clock: &TempoClock, tick: u64) -> u64 {
    let f = clock.frame_at(tick);
    if f < 0.0 {
        0
    } else {
        f as u64
    }
}

/// `frame_of`, remembering the last tick: nearly every event of black MIDI is \[99\]
fn frame_now(clock: &mut TempoClock, tick: u64) -> u64 {
    let f = clock.frame_at_cached(tick);
    if f < 0.0 {
        0
    } else {
        f as u64
    }
}

/// One window through one pairing: its notes and the window's controllers, \[100\]
fn pair_window(bank: &Bank, pair: &mut Pairing, clock: &mut TempoClock, ctls: &[CtlEv], notes: &[NoteEv]) {
    let (mut ci, mut ni) = (0usize, 0usize);
    loop {
        let take_ctl = match (ctls.get(ci), notes.get(ni)) {
            (Some(c), Some(n)) => c.at < n.at,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => return,
        };
        if take_ctl {
            let c = ctls[ci];
            ci += 1;
            if let Ctl::Tempo(us) = c.ctl {
                clock.set_tempo(c.at.tick, us);
                continue;
            }
            let f = frame_now(clock, c.at.tick);
            match c.ctl {
                Ctl::Sustain(down) => pair.set_sustain(c.ch, down, f),
                Ctl::Sostenuto(down) => pair.set_sostenuto(c.ch, down, f),
                Ctl::SoundOff => {
                    pair.all_sound_off(c.ch, f, true);
                    pair.cuts_seen[c.ch as usize] += 1;
                }
                Ctl::Reset => {
                    pair.chans.reset(c.ch);
                    pair.reset_controllers(c.ch, f);
                }
                Ctl::Chan(ev) => pair.chans.apply(bank, &ev),
                Ctl::NotesOff => pair.all_notes_off(c.ch, f),
                Ctl::Tempo(_) => unreachable!(),
            }
        } else {
            let n = notes[ni];
            ni += 1;
            let f = frame_now(clock, n.at.tick);
            if n.vel == 0 {
                pair.note_offs(n.ch, n.key, f, n.count, n.at.track);
            } else {
                pair.note_on(n.ch, n.key, n.vel, f, n.count, n.at);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, bound: u64) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) % bound.max(1)
        }
    }

    /// The merge is a stable sort by tick over the buffers laid end to end, \[101\]
    #[test]
    fn a_warp_is_the_integral_of_its_pitch() {
        let mut w = Warp::default();
        assert!(!w.moves_at_all());
        assert_eq!(w.tau(1234), 1234.0);
        // A pitch set at the start and left there moves nothing.
        w.change(0, 2.0);
        assert!(!w.moves_at_all());
        assert_eq!(w.tau(10), 20.0);
        w.change(0, 1.0);
        w.change(100, 2.0);
        w.change(300, 0.5);
        w.change(300, 0.25);
        w.change(1000, 1.0);
        assert!(w.moves_at_all());
        for (f, t) in [(0u64, 0.0), (100, 100.0), (150, 200.0), (300, 500.0), (500, 550.0), (1000, 675.0), (1010, 685.0)] {
            assert_eq!(w.tau(f), t, "frame {f}");
            assert_eq!(w.frame(t), f as f64, "tau {t}");
        }
        assert!(!w.moves(0, 99) && w.moves(0, 100) && w.moves(99, 100) && !w.moves(100, 299) && !w.moves(1000, 5000));
        let runs = w.runs(50, 1100, 64);
        let mut f = 50u64;
        for r in &runs {
            assert_eq!(r[0] as u64, f, "a gap in the runs");
            let t = r[1] as f64 + f32::from_bits(r[2]) as f64;
            assert_eq!(t, w.tau(f));
            assert_eq!(f32::from_bits(r[3]) as f64, w.tau(f + 1) - w.tau(f));
            assert!(r[4] <= 64 && !w.moves(f, f + r[4] as u64 - 1), "a run across a change");
            f += r[4] as u64;
        }
        assert_eq!(f, 1100);
        // Kept for the next key: the same runs, for other frames too, and made again after a change.
        assert_eq!(*w.runs_kept(50, 1100, 64), runs[..]);
        assert!(matches!(w.runs_kept(50, 1100, 64), std::borrow::Cow::Borrowed(_)));
        assert_eq!(*w.runs_kept(0, 700, 64), w.runs(0, 700, 64)[..]);
        w.change(1050, 3.0);
        assert_eq!(*w.runs_kept(50, 1100, 64), w.runs(50, 1100, 64)[..]);
        assert_ne!(*w.runs_kept(50, 1100, 64), runs[..]);
    }

    #[test]
    fn a_controller_reads_back_as_it_was_written() {
        let at = Place { tick: (1 << 40) + 5, track: 70_000, seq: (1 << 33) + 9 };
        let ctls = [
            Ctl::Tempo(u32::MAX - 3),
            Ctl::Sustain(true),
            Ctl::Sustain(false),
            Ctl::Sostenuto(true),
            Ctl::SoundOff,
            Ctl::Reset,
            Ctl::NotesOff,
            Ctl::Chan(Event::Cc { ch: 200, num: 74, val: 127 }),
            Ctl::Chan(Event::Program { ch: 200, val: 9 }),
            Ctl::Chan(Event::PitchBend { ch: 200, val: -8192 }),
            Ctl::Chan(Event::DrumPart { ch: 200, map: 2 }),
            Ctl::Chan(Event::Tune { ch: 200, pc: 11, units: -123_456 }),
            Ctl::Chan(Event::KeyTune { bank: 3, prog: 4, key: 5, units: 987_654 }),
            Ctl::Chan(Event::ResetParts),
        ];
        for ctl in ctls {
            let ch = if matches!(ctl, Ctl::Chan(Event::KeyTune { .. } | Event::ResetParts) | Ctl::Tempo(_)) { 0 } else { 200 };
            let c = CtlEv { at, ch, ctl };
            assert_eq!(CtlEv::unpack(&c.pack()), c);
        }
    }

    /// Runs on disk and what stayed in memory merge into the stream's order, \[102\]
    #[test]
    fn controllers_on_disk_walk_in_stream_order() {
        let mut rng = Lcg(5);
        let mut want: Vec<CtlEv> = (0..5000u64)
            .map(|seq| CtlEv { at: Place { tick: rng.next(900), track: rng.next(7) as u32, seq }, ch: rng.next(256) as u8, ctl: Ctl::Chan(Event::Cc { ch: 0, num: 7, val: 1 }) })
            .map(|c| CtlEv { ctl: Ctl::Chan(Event::Cc { ch: c.ch, num: 7, val: (c.at.seq % 128) as u8 }), ..c })
            .collect();
        let dir = std::env::temp_dir();
        for budget in [1usize, 7, 1000, 1 << 20] {
            let mut sink = CtlSink::default();
            for part in want.chunks(13) {
                sink.add(&mut part.to_vec(), budget, Some(&dir));
            }
            assert_eq!(sink.count, want.len() as u64);
            assert_eq!(sink.disk.is_some(), budget <= 1000, "budget {budget}");
            let mut mem = std::mem::take(&mut sink.held);
            mem.sort_unstable_by_key(|c| c.at);
            let runs = sink.disk.iter().flat_map(|d| &d.runs).map(|&(off, left)| CtlRun { off, left, buf: Vec::new(), i: 0 }).collect();
            let mut walk = CtlWalk { mem: &mem, file: sink.disk.as_ref().map(|d| &d.file), runs, bytes: Vec::new(), out: Vec::new() };
            let mut got: Vec<CtlEv> = Vec::new();
            for end in (100..=1000).step_by(100) {
                let w = walk.window(end).unwrap();
                assert!(w.iter().all(|c| c.at.tick < end && c.at.tick + 100 >= end), "budget {budget}: a window holds a stranger");
                got.extend_from_slice(w);
            }
            let mut sorted = want.clone();
            sorted.sort_unstable_by_key(|c| c.at);
            assert_eq!(got, sorted, "budget {budget}");
        }
        want.clear();
    }

    #[test]
    fn the_merge_is_a_stable_sort_by_tick() {
        let mut rng = Lcg(29);
        let (mut out, mut bins) = (Vec::new(), Vec::new());
        // Events, the ticks they fall on from the window's start, its length.
        let cases: [(usize, u64, u64); 7] =
            [(3000, 500, 500), (40, 500, 500), (3000, 500, u64::MAX / 2), (3000, 90_000, 90_000), (500, 1 << 40, 1 << 40), (1, 1, 1), (0, 1, 1)];
        for (n, span, len) in cases {
            for start in [0u64, 7_000_000] {
                let mut bufs: Vec<Vec<Vec<NoteEv>>> = vec![vec![Vec::new(), Vec::new()]; 3];
                for i in 0..n {
                    let w = rng.next(3) as usize;
                    let e = NoteEv { at: Place { tick: start + rng.next(span), track: w as u32, seq: i as u64 }, ch: 0, key: 60, vel: 1, count: 1 };
                    bufs[w][rng.next(2) as usize].push(e);
                }
                for sub in 0..2 {
                    let mut want: Vec<NoteEv> = bufs.iter().flat_map(|w| w[sub].iter().copied()).collect();
                    want.sort_by_key(|e| e.at.tick);
                    let end = if len == u64::MAX / 2 { u64::MAX } else { start + len };
                    merge_by_tick(&bufs, sub, (start, end), &mut out, &mut bins);
                    let places = |v: &[NoteEv]| v.iter().map(|e| e.at).collect::<Vec<_>>();
                    assert_eq!(places(&out), places(&want), "{n} events over {span} ticks of a window of {len}");
                }
            }
        }
    }
}
