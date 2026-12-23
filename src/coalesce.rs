// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Duplicate-note coalescing, `Config::coalesce`: N note-ons that would build N \[1\]

use crate::agree::{Agreement, Controls};
use crate::bank::PreviewLayer;
use crate::config::Config;
use crate::driver::{with_channel, with_velocity, QuietPairs};
use crate::edo31;
use crate::midi::{Event, MidiStream, TempoClock, CHANNELS};
use crate::snap::Dec;
use crate::voice::GateTable;
use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

/// `GroupKey::release` of a note-on whose release the look-ahead gave up on: it \[2\]
pub const UNKNOWN: Token = SOLO;

/// What became of a note-on: the tick that released it, below `SKIPPED`, or one \[3\]
type Token = u32;
/// The release token of a note-on that is still sounding when the file ends.
pub const EOF: Token = Token::MAX - 2;
/// Not released yet.
const OPEN: Token = Token::MAX;
/// Note-ons read between sweeps of every slot's open queue for spent entries. \[4\]
const SWEEP_EVERY: u64 = 1 << 22;
/// Unmerged: nothing else was struck on its slot on its tick, or it outlived the \[5\]
const SOLO: Token = Token::MAX - 1;
/// Skipped by `--min-velocity`, so unmerged whatever comes: decided at once. \[6\]
const SKIPPED: Token = Token::MAX - 3;

/// The token of a note-on released on `tick`. One released past the ticks a \[7\]
#[inline]
fn released_on(tick: u64) -> Token {
    if tick < SKIPPED as u64 {
        tick as Token
    } else {
        SOLO
    }
}

/// One note-on's decision, from the driver's next one on. \[8\]
#[derive(Clone, Copy)]
struct Entry {
    /// `OPEN`, `SOLO`, `EOF`, or the tick that released it.
    token: Token,
    /// Its slot and velocity (`check`), which the driver's note-on must match, \[9\]
    check: u32,
}

/// The bits of `Entry::check` that say which note-on it is, and where the class is.
const WHO: u32 = (1 << CLASS) - 1;
const CLASS: u32 = 22;

#[inline]
fn check(slot: usize, vel: u8, class: u8) -> u32 {
    (slot as u32) << 7 | (vel & 0x7F) as u32 | (class as u32) << CLASS
}

impl Entry {
    #[inline]
    fn ch(self) -> u8 {
        (self.check >> 14) as u8
    }

    #[inline]
    fn class(self) -> u8 {
        (self.check >> CLASS) as u8
    }

    #[inline]
    fn filed(self, class: u8) -> Entry {
        Entry { check: self.check & !(0xFF << CLASS) | (class as u32) << CLASS, ..self }
    }

    /// Released, and waiting out its tail.
    #[inline]
    fn waits(self) -> bool {
        self.token != OPEN && self.check & RUN != 0
    }
}

/// In `Entry::check`: decided unmerged because it outlived the budget. Above \[10\]
const FORCED: u32 = 1 << 31;

/// In `Entry::check`: the first of a run of waiting note-ons, which carries the \[11\]
const RUN: u32 = 1 << 30;

/// A run of note-ons waiting for their release: struck on one slot on one tick \[12\]
#[derive(Clone, Copy)]
struct Waiting {
    ordinal: u32,
    number: u32,
    count: u32,
}

/// What the budget counts, in bytes: an entry for each note-on read and not yet \[13\]
const ENTRY_BYTES: u64 = std::mem::size_of::<Entry>() as u64;
const RUN_BYTES: u64 = std::mem::size_of::<Waiting>() as u64;
/// And for each note-on waiting out its tail. [`Tails`] takes less than this for \[14\]
const DUE_BYTES: u64 = 16;

/// The note-ons released and waiting out their tails, in the order they were \[15\]
#[derive(Default)]
struct Tails {
    /// The low bits of their numbers, as in [`Waiting`].
    numbers: VecDeque<u32>,
    /// The last frame of a tail, and how many of `numbers` in a row end on it: at \[16\]
    ends: VecDeque<(u64, u64)>,
}

impl Tails {
    #[inline]
    fn push(&mut self, number: u32, until: u64, head: u64) {
        if self.numbers.len() == self.numbers.capacity() {
            self.make_room(head);
        }
        self.numbers.push_back(number);
        match self.ends.back_mut() {
            Some(e) if e.0 == until => e.1 += 1,
            _ => self.ends.push_back((until, 1)),
        }
    }

    /// Full: drop the spent ones, and grow only if that frees less than a quarter. \[17\]
    #[cold]
    fn make_room(&mut self, head: u64) {
        self.prune(head);
        let cap = self.numbers.capacity();
        if self.numbers.len() > cap / 4 * 3 {
            self.numbers.reserve_exact(cap * 2 - self.numbers.len());
        }
    }

    /// Drop those already handed on.
    fn prune(&mut self, head: u64) {
        let spent = |n: &u32| past_head(*n, head) < 0;
        let mut from = 0;
        for e in &mut self.ends {
            let to = from + e.1 as usize;
            e.1 -= self.numbers.range(from..to).filter(|n| spent(n)).count() as u64;
            from = to;
        }
        self.ends.retain(|e| e.1 > 0);
        self.numbers.retain(|n| !spent(n));
    }

    /// Drop the spent ones, and give memory back once a burst has gone by.
    fn sweep(&mut self, head: u64) {
        self.prune(head);
        let want = (self.numbers.len() * 2).max(1024);
        if want * 4 <= self.numbers.capacity() {
            self.numbers.shrink_to(want);
        }
    }

    fn clear(&mut self) {
        self.numbers.clear();
        self.ends.clear();
    }
}

/// The first channel to strike a key on the tick numbered `gen`.
#[derive(Clone, Copy, Default)]
struct Struck {
    gen: u32,
    ch: u8,
}

/// What `Config::coalesce_channels` needs of the stream.
struct Across {
    /// Frames from a release to the end of the longest tail merged across channels.
    tail: u64,
    clock: TempoClock,
    agree: Agreement,
    struck: [Struck; 128],
    /// Ticks on which a note-on that may join another channel's was struck: the \[18\]
    ticks: VecDeque<(u64, u64)>,
}

/// How far note-on `number` is past `head`, from its low 32 bits: negative for \[19\]
#[inline]
fn past_head(number: u32, head: u64) -> i32 {
    number.wrapping_sub(head as u32) as i32
}

/// Entries the ring starts with, and the fewest it gives memory back to: 64 KiB.
const RING_MIN: usize = 1 << 13;

/// The note-ons read and not yet handed on, in one flat ring whose length is a \[20\]
struct Ring {
    buf: Vec<u64>,
    /// The first entry's number, and how many there are.
    head: u64,
    len: usize,
}

impl Ring {
    fn new() -> Self {
        Ring { buf: vec![0; RING_MIN], head: 0, len: 0 }
    }

    fn clear(&mut self) {
        (self.head, self.len) = (0, 0);
    }

    #[inline]
    fn at(&self, number: u32) -> usize {
        number as usize & (self.buf.len() - 1)
    }

    /// The entry of the note-on whose number ends in `number`, which is held.
    #[inline]
    fn get(&self, number: u32) -> Entry {
        let w = self.buf[self.at(number)];
        Entry { token: w as u32, check: (w >> 32) as u32 }
    }

    #[inline]
    fn set(&mut self, number: u32, e: Entry) {
        let i = self.at(number);
        self.buf[i] = e.token as u64 | (e.check as u64) << 32;
    }

    #[inline]
    fn front(&self) -> Option<Entry> {
        (self.len > 0).then(|| self.get(self.head as u32))
    }

    #[inline]
    fn push_back(&mut self, e: Entry) {
        if self.len == self.buf.len() {
            self.resize(self.len * 2);
        }
        self.len += 1;
        self.set((self.head + self.len as u64 - 1) as u32, e);
    }

    #[inline]
    fn pop_front(&mut self) {
        debug_assert!(self.len > 0);
        self.head += 1;
        self.len -= 1;
    }

    /// Give memory back once a burst has gone by.
    fn shrink(&mut self) {
        let want = (self.len * 2).next_power_of_two().max(RING_MIN);
        if want * 4 <= self.buf.len() {
            self.resize(want);
        }
    }

    #[cold]
    fn resize(&mut self, to: usize) {
        let old = std::mem::replace(&mut self.buf, vec![0; to]);
        for i in 0..self.len {
            let n = (self.head as u32).wrapping_add(i as u32) as usize;
            self.buf[n & (to - 1)] = old[n & (old.len() - 1)];
        }
    }
}

/// All the reader knows of one (channel, key), on one cache line. An event is on \[21\]
#[repr(align(64))]
#[derive(Default)]
struct Slot {
    /// `GateTable`'s counters: note-ons, note-offs published, note-offs a pedal \[22\]
    on: u32,
    off: u32,
    pending: u32,
    sost: u32,
    /// The slot's first note-on on the tick numbered `gen`, its ordinal, and what \[23\]
    gen: u32,
    first_ordinal: u32,
    first: u64,
    /// The slot's note-ons not yet released that share their tick with another, \[24\]
    waiting: VecDeque<Waiting>,
}

/// In `Pairing::pedals`.
const SUSTAIN: u8 = 1;
const SOSTENUTO: u8 = 2;

/// Which note-off ends which note-on: `GateTable`'s rules, and only them, with \[25\]
struct Pairing {
    slots: Vec<Slot>,
    /// Which pedals are down, per channel.
    pedals: [u8; CHANNELS],
}

/// The second reader: the stream, the pairing, and the note-ons read and not \[26\]
struct Reader {
    stream: MidiStream,
    /// For a gate table to load on `resync`, and the routing and pairing options.
    cfg: Config,
    pairs: Pairing,
    quiet: Option<QuietPairs>,
    /// The next event to read, ahead of the stream: the one the driver had \[27\]
    injected: Option<(u64, Event)>,
    pending: Pending,
    /// The tick being read, and the number of its first note-on.
    tick: u64,
    tick_first: u64,
    /// Counts ticks, so that `Slot::gen` says whether its first note-on is this \[28\]
    tick_gen: u32,
    /// Note-ons read since the last sweep of every slot for spent entries.
    since_sweep: u64,
    /// `Config::coalesce_budget`.
    budget: u64,
    /// The stream is over, and every entry is decided.
    done: bool,
    /// Under `Config::coalesce_channels`, once `Lookahead::set_tail` has been told \[29\]
    across: Option<Box<Across>>,
}

/// Where a driver that has loaded a saved state is, for `Lookahead::resync`: its \[30\]
pub(crate) struct Place {
    pub controls: Vec<Controls>,
    pub clock: TempoClock,
}

/// The note-ons read and not yet handed on.
struct Pending {
    /// One entry each, by number, counting from where the reader started.
    fifo: Ring,
    /// Entries still `OPEN` that begin a run (`RUN`), so the budget counts the \[31\]
    runs: u64,
    /// The note-ons waiting out their tails, and how many of them are still held.
    due: Tails,
    waits: u64,
    /// The last frame of the tail of a note-on released on the tick being read.
    until: u64,
}

impl Pending {
    /// Note-on `number` is released on `tick`, if it is still held and open.
    #[inline]
    fn release(&mut self, number: u32, tick: u64) {
        if past_head(number, self.fifo.head) < 0 {
            return;
        }
        let e = self.fifo.get(number);
        if e.token == OPEN {
            self.runs -= (e.check & RUN != 0) as u64;
            let token = released_on(tick);
            let mut check = e.check & !RUN;
            if e.class() != e.ch() && token != SOLO {
                check |= RUN;
                self.waits += 1;
                self.due.push(number, self.until, self.fifo.head);
            }
            self.fifo.set(number, Entry { token, check });
        }
    }

    /// What the budget counts.
    #[inline]
    fn bytes(&self) -> u64 {
        ENTRY_BYTES * self.fifo.len as u64 + RUN_BYTES * self.runs + DUE_BYTES * self.waits
    }
}

impl Waiting {
    /// The run without its first `k`.
    #[inline]
    fn drop_first(&mut self, k: u32) {
        self.ordinal = self.ordinal.wrapping_add(k);
        self.number = self.number.wrapping_add(k);
        self.count -= k;
    }
}

impl Slot {
    /// `n` more note-offs of this slot are published, by an event on `tick`: the \[32\]
    #[inline]
    fn release(&mut self, n: u32, tick: u64, pending: &mut Pending) {
        let before = self.off;
        self.off = before.wrapping_add(n);
        while let Some(w) = self.waiting.front_mut() {
            // [33]
            let skip = w.ordinal.wrapping_sub(before).wrapping_sub(1);
            if skip >= n {
                break;
            }
            let k = w.count.min(n - skip);
            for i in 0..k {
                pending.release(w.number.wrapping_add(i), tick);
            }
            w.drop_first(k);
            if w.count > 0 {
                break;
            }
            self.waiting.pop_front();
        }
    }

    /// Forget the waiting note-ons already handed on, numbered below `head`. \[34\]
    #[inline]
    fn prune(&mut self, head: u64) {
        while let Some(w) = self.waiting.front_mut() {
            let spent = past_head(w.number, head);
            if spent >= 0 {
                break;
            }
            w.drop_first(w.count.min(spent.unsigned_abs()));
            if w.count > 0 {
                break;
            }
            self.waiting.pop_front();
        }
    }

    /// The slot's first note-on on this tick has company after all, and waits \[35\]
    #[inline]
    fn open_first(&mut self, head: u64, tick: u64, pending: &mut Pending) {
        let first = self.first;
        if first < head {
            return;
        }
        let mut e = pending.fifo.get(first as u32);
        if e.token != SOLO {
            return;
        }
        if self.off.wrapping_sub(self.first_ordinal) as i32 >= 0 {
            e.token = released_on(tick);
        } else {
            self.prune(head);
            e.token = OPEN;
            e.check |= RUN;
            pending.runs += 1;
            self.waiting.push_back(Waiting { ordinal: self.first_ordinal, number: first as u32, count: 1 });
        }
        pending.fifo.set(first as u32, e);
    }

    /// Notes struck and not let go, whether or not a pedal holds them.
    #[inline]
    fn sounding(&self) -> u32 {
        self.on.wrapping_sub(self.off)
    }
}

impl Across {
    /// Note-on `number`, whose tail is over, under its class.
    fn file(&self, number: u64, e: Entry) -> Entry {
        let i = self.ticks.partition_point(|t| t.1 <= number);
        e.filed(self.agree.class(e.ch(), e.class(), self.ticks[i - 1].0))
    }
}

impl Pairing {
    fn new() -> Self {
        Pairing { slots: (0..CHANNELS * 128).map(|_| Slot::default()).collect(), pedals: [0; CHANNELS] }
    }

    /// The counts `gates` holds, and nothing waiting.
    fn load(&mut self, gates: &GateTable) {
        for (s, slot) in self.slots.iter_mut().enumerate() {
            let [on, off, pending, sost] = gates.counts(s);
            slot.waiting.clear();
            (slot.on, slot.off, slot.pending, slot.sost) = (on, off, pending, sost);
        }
        for (ch, p) in self.pedals.iter_mut().enumerate() {
            let (sustain, sostenuto) = gates.pedals(ch as u8);
            *p = if sustain { SUSTAIN } else { 0 } | if sostenuto { SOSTENUTO } else { 0 };
        }
    }

    fn channel(&mut self, ch: u8) -> &mut [Slot] {
        &mut self.slots[ch as usize * 128..][..128]
    }

    /// `GateTable::note_off`.
    #[inline]
    fn note_off(&mut self, ch: u8, key: u8, tick: u64, pending: &mut Pending) {
        let pedals = self.pedals[ch as usize];
        let slot = &mut self.slots[GateTable::slot(ch, key)];
        if pedals == 0 {
            if slot.off != slot.on {
                slot.release(1, tick, pending);
            }
            return;
        }
        if slot.off.wrapping_add(slot.pending) == slot.on {
            return;
        }
        let caught = pedals & SOSTENUTO != 0 && slot.sost > 0;
        slot.sost -= caught as u32;
        if caught || pedals & SUSTAIN != 0 {
            slot.pending += 1;
        } else {
            slot.release(1, tick, pending);
        }
    }

    /// `GateTable`'s pedals, resets and all-off messages, by controller.
    fn controller(&mut self, ch: u8, num: u8, val: u8, tick: u64, pending: &mut Pending) {
        match num {
            64 => self.sustain(ch, val >= 64, tick, pending),
            66 => self.sostenuto(ch, val >= 64, tick, pending),
            120 => {
                for s in self.channel(ch) {
                    s.release(s.sounding(), tick, pending);
                    (s.pending, s.sost) = (0, 0);
                }
            }
            121 => {
                self.sostenuto(ch, false, tick, pending);
                self.sustain(ch, false, tick, pending);
            }
            123..=127 => {
                let sustained = self.pedals[ch as usize] & SUSTAIN != 0;
                for s in self.channel(ch) {
                    let held = if sustained { s.sounding() } else { s.pending + s.sost };
                    s.release(s.sounding() - held, tick, pending);
                    (s.pending, s.sost) = (held, 0);
                }
            }
            _ => {}
        }
    }

    fn sustain(&mut self, ch: u8, down: bool, tick: u64, pending: &mut Pending) {
        let p = &mut self.pedals[ch as usize];
        if down == (*p & SUSTAIN != 0) {
            return;
        }
        *p ^= SUSTAIN;
        if *p == 0 {
            self.flush(ch, tick, pending);
        }
    }

    fn sostenuto(&mut self, ch: u8, down: bool, tick: u64, pending: &mut Pending) {
        let p = &mut self.pedals[ch as usize];
        if down == (*p & SOSTENUTO != 0) {
            return;
        }
        *p ^= SOSTENUTO;
        let up = *p == 0;
        for s in self.channel(ch) {
            s.sost = if down { s.sounding().wrapping_sub(s.pending) } else { 0 };
        }
        if up {
            self.flush(ch, tick, pending);
        }
    }

    /// Both pedals are up: what they held is published.
    fn flush(&mut self, ch: u8, tick: u64, pending: &mut Pending) {
        for s in self.channel(ch) {
            let n = std::mem::take(&mut s.pending);
            if n != 0 {
                s.release(n, tick, pending);
            }
        }
    }
}

impl Reader {
    fn new(cfg: &Config, stream: MidiStream) -> Self {
        Reader {
            stream,
            cfg: cfg.clone(),
            pairs: Pairing::new(),
            quiet: (cfg.min_velocity > 1).then(QuietPairs::new),
            injected: None,
            pending: Pending { fifo: Ring::new(), runs: 0, due: Tails::default(), waits: 0, until: 0 },
            tick: u64::MAX,
            tick_first: 0,
            tick_gen: 1,
            since_sweep: 0,
            budget: cfg.coalesce_budget,
            done: false,
            across: None,
        }
    }

    fn set_tail(&mut self, tail: u64) {
        let cfg = &self.cfg;
        // [36]
        if !cfg.coalesce_channels || tail == 0 || cfg.edo31 || cfg.phase.active() {
            return;
        }
        self.across = Some(Box::new(Across {
            tail,
            clock: TempoClock::with_timing(self.stream.division, cfg.sample_rate, cfg.timing()),
            agree: Agreement::new(),
            struck: [Struck::default(); 128],
            ticks: VecDeque::new(),
        }));
    }

    /// The tick being read is over and `tick` begins, or the stream has ended: \[37\]
    fn turn(&mut self, tick: Option<u64>) {
        let Some(x) = &mut self.across else { return };
        if self.tick != u64::MAX {
            x.agree.settle(self.tick);
        }
        let now = tick.map_or(u64::MAX, |t| x.clock.frame_at(t) as u64);
        let p = &mut self.pending;
        while p.due.ends.front().is_some_and(|e| e.0 < now) {
            let (_, count) = p.due.ends.pop_front().expect("just seen");
            for number in p.due.numbers.drain(..count as usize) {
                let past = past_head(number, p.fifo.head);
                if past >= 0 {
                    let e = p.fifo.get(number);
                    p.fifo.set(number, x.file(p.fifo.head + past as u64, Entry { check: e.check & !RUN, ..e }));
                    p.waits -= 1;
                }
            }
        }
        p.until = now.saturating_add(x.tail);
        while x.ticks.len() > 1 && x.ticks[1].1 <= p.fifo.head {
            x.ticks.pop_front();
        }
    }

    /// The number the next note-on read takes.
    #[inline]
    fn read(&self) -> u64 {
        self.pending.fifo.head + self.pending.fifo.len as u64
    }

    /// See `Lookahead::resync`.
    fn resync(
        &mut self,
        stream_state: &[u8],
        pending: Option<(u64, Event)>,
        gates_state: &[u8],
        quiet: Option<QuietPairs>,
        place: Place,
    ) -> Result<()> {
        let mut d = Dec::new(stream_state);
        self.stream.load_state(&mut d).context("the look-ahead's MIDI stream")?;
        d.finish()?;
        let mut gates = GateTable::new(&self.cfg);
        let mut d = Dec::new(gates_state);
        gates.load_state(&mut d).context("the look-ahead's gate table")?;
        d.finish()?;
        if let Some(x) = &mut self.across {
            x.agree.load(&place.controls, gates.channels());
            x.clock = place.clock;
            x.ticks.clear();
        }
        gates.grow(CHANNELS);
        self.pairs.load(&gates);
        self.quiet = quiet;
        self.injected = pending;
        self.pending.fifo.clear();
        self.pending.runs = 0;
        self.pending.due.clear();
        self.pending.waits = 0;
        // No event is on this tick, so the first one read starts a new `tick_gen`.
        self.tick = u64::MAX;
        self.tick_first = 0;
        self.since_sweep = 0;
        self.done = false;
        Ok(())
    }

    /// The next note-on's decision, in stream order; `None` once the stream \[38\]
    fn next_decision(&mut self) -> Option<Entry> {
        loop {
            if let Some(e) = self.pending.fifo.front() {
                let head = self.pending.fifo.head;
                let decided =
                    e.token == SKIPPED || self.done || (e.token != OPEN && !e.waits() && head < self.tick_first);
                if decided {
                    self.pending.fifo.pop_front();
                    debug_assert_ne!(e.token, OPEN);
                    return Some(if e.token == SKIPPED { Entry { token: SOLO, ..e } } else { e });
                }
                // [39]
                if self.pending.bytes() >= self.budget {
                    let e = if e.class() == e.ch() { e } else { e.filed(e.ch()) };
                    if e.waits() && head < self.tick_first {
                        self.pending.waits -= 1;
                        self.pending.fifo.pop_front();
                        return Some(Entry { check: e.check & !RUN, ..e });
                    }
                    self.pending.waits -= e.waits() as u64;
                    self.pending.runs -= (e.token == OPEN && e.check & RUN != 0) as u64;
                    self.pending.fifo.pop_front();
                    return Some(Entry { token: SOLO, check: e.check | FORCED });
                }
            }
            if !self.step() && self.pending.fifo.len == 0 {
                return None;
            }
        }
    }

    /// Read one event. False at the end of the stream.
    fn step(&mut self) -> bool {
        let Some((tick, ev)) = self.injected.take().or_else(|| self.stream.next()) else {
            if !self.done {
                self.turn(None);
                let across = &self.across;
                let fifo = &mut self.pending.fifo;
                for n in fifo.head..fifo.head + fifo.len as u64 {
                    let e = fifo.get(n as u32);
                    if e.token == OPEN {
                        let e = Entry { token: EOF, check: e.check & !RUN };
                        let e = if e.class() == e.ch() { e } else { across.as_ref().expect("a class").file(n, e) };
                        fifo.set(n as u32, e);
                    }
                }
                self.pending.runs = 0;
                for s in &mut self.pairs.slots {
                    s.waiting.clear();
                }
                self.done = true;
            }
            return false;
        };
        if tick != self.tick {
            self.turn(Some(tick));
            self.tick = tick;
            self.tick_first = self.read();
            self.tick_gen = self.tick_gen.wrapping_add(1);
        }
        if let Some(x) = &mut self.across {
            match ev {
                Event::Tempo(us) => x.clock.set_tempo(tick, us),
                _ => x.agree.event(&ev, tick),
            }
        }
        if !self.cfg.edo31 {
            self.event(ev, tick);
            return true;
        }
        // [40]
        match ev {
            Event::NoteOn { ch, key, vel } => {
                let (ch, key) = edo31::map_note(ch, key);
                self.event(Event::NoteOn { ch, key, vel }, tick);
            }
            Event::NoteOff { ch, key } => {
                let (ch, key) = edo31::map_note(ch, key);
                self.event(Event::NoteOff { ch, key }, tick);
            }
            Event::Cc { ch, num, val } => match edo31::triplet(ch) {
                Some(t) => {
                    for ch in t {
                        self.event(Event::Cc { ch, num, val }, tick);
                    }
                }
                None => self.event(ev, tick),
            },
            _ => {}
        }
        true
    }

    /// One event on one channel, as the driver's `handle_one` moves the gates.
    #[inline]
    fn event(&mut self, ev: Event, tick: u64) {
        match ev {
            Event::NoteOn { ch, key, vel } => self.note_on(ch, key, vel, tick),
            Event::NoteOff { ch, key } => {
                if let Some(q) = &mut self.quiet {
                    if q.pop(GateTable::slot(ch, key)) {
                        return;
                    }
                }
                self.pairs.note_off(ch, key, tick, &mut self.pending);
            }
            Event::Cc { ch, num, val } => self.pairs.controller(ch, num, val, tick, &mut self.pending),
            _ => {}
        }
    }

    #[inline]
    fn note_on(&mut self, ch: u8, key: u8, vel: u8, tick: u64) {
        let s = GateTable::slot(ch, key);
        let n = self.read();
        let mut check = check(s, vel, ch);
        if let Some(q) = &mut self.quiet {
            let skip = vel < self.cfg.min_velocity;
            q.push(s, skip);
            if skip {
                self.pending.fifo.push_back(Entry { token: SKIPPED, check });
                return;
            }
        }
        // The first channel to strike the key on this tick, if it was another.
        let mut other = None;
        if let Some(x) = &mut self.across {
            let k = &mut x.struck[key as usize & 127];
            if k.gen != self.tick_gen {
                *k = Struck { gen: self.tick_gen, ch };
            } else if k.ch != ch {
                other = Some(k.ch);
                check = self::check(s, vel, k.ch);
                if x.ticks.back().is_none_or(|t| t.0 != tick) {
                    x.ticks.push_back((tick, self.tick_first));
                }
            }
        }
        let head = self.pending.fifo.head;
        let slot = &mut self.pairs.slots[s];
        slot.on = slot.on.wrapping_add(1);
        let alone = slot.gen != self.tick_gen;
        if alone {
            slot.gen = self.tick_gen;
            slot.first = n;
            slot.first_ordinal = slot.on;
        }
        if alone && other.is_none() {
            // Alone so far, and unmerged if it stays so.
            self.pending.fifo.push_back(Entry { token: SOLO, check });
        } else {
            // [41]
            if let Some(first) = other {
                self.pairs.slots[GateTable::slot(first, key)].open_first(head, tick, &mut self.pending);
            }
            let slot = &mut self.pairs.slots[s];
            slot.prune(head);
            if !alone {
                slot.open_first(head, tick, &mut self.pending);
            }
            // [42]
            let run = match slot.waiting.back_mut() {
                Some(w)
                    if w.ordinal.wrapping_add(w.count) == slot.on
                        && w.number.wrapping_add(w.count) == n as u32
                        && past_head(w.number, self.tick_first) >= 0 =>
                {
                    w.count += 1;
                    0
                }
                _ => {
                    slot.waiting.push_back(Waiting { ordinal: slot.on, number: n as u32, count: 1 });
                    self.pending.runs += 1;
                    RUN
                }
            };
            self.pending.fifo.push_back(Entry { token: OPEN, check: check | run });
        }
        // Every slot now and then, for the spent ones no note touches again.
        self.since_sweep += 1;
        if self.since_sweep >= SWEEP_EVERY {
            self.sweep();
        }
    }

    #[cold]
    fn sweep(&mut self) {
        self.since_sweep = 0;
        self.pending.fifo.shrink();
        let head = self.pending.fifo.head;
        self.pending.due.sweep(head);
        for s in &mut self.pairs.slots {
            s.prune(head);
            // A queue that grew large in a burst gives its memory back.
            if s.waiting.is_empty() && s.waiting.capacity() > 1024 {
                s.waiting.shrink_to_fit();
            }
        }
    }
}

// ---- the reader alone, for the harness -------------------------------------------

/// What [`run_reader`] reports.
#[derive(Default)]
pub struct ReaderRun {
    /// Note-ons decided: every note-on in the stream.
    pub decisions: u64,
    /// Of those, forced unmerged by the budget.
    pub forced: u64,
    /// The most the reader held as it handed a decision on, in the bytes the \[43\]
    pub peak_bytes: u64,
}

/// The look-ahead alone, inline, over the whole of `stream`: how fast it \[44\]
pub fn run_reader(cfg: &Config, stream: MidiStream) -> ReaderRun {
    let mut r = Reader::new(cfg, stream);
    let mut run = ReaderRun::default();
    loop {
        run.peak_bytes = run.peak_bytes.max(r.pending.bytes());
        let Some(e) = r.next_decision() else { return run };
        run.decisions += 1;
        run.forced += (e.check & FORCED != 0) as u64;
    }
}

// ---- the reader on a thread of its own ---------------------------------------

/// Decisions handed from the reader's thread to the drain's at once. A channel \[45\]
const BATCH: usize = 4096;
/// Batches the reader may have ready before it waits for the drain. With the \[46\]
const BATCHES: usize = 4;

struct Batch {
    entries: Vec<Entry>,
    /// The reader has no more note-ons after these.
    last: bool,
}

/// The reader running on its own thread, as the drain's end sees it.
struct Running {
    rx: Receiver<Batch>,
    /// Emptied batches, back to the reader to fill again.
    back: Sender<Vec<Entry>>,
    stop: Arc<AtomicBool>,
    thread: JoinHandle<Box<Reader>>,
}

/// The look-ahead, as the driver asks it: one decision per note-on, in order. \[47\]
pub struct Lookahead {
    /// The reader while it is not running on its thread: before the first \[48\]
    reader: Option<Box<Reader>>,
    threaded: bool,
    across: bool,
    run: Option<Running>,
    /// Decisions handed over and not yet asked for, from `at` on.
    batch: Vec<Entry>,
    at: usize,
    /// The reader has handed over its last decision.
    over: bool,
    /// The driver asked for a note-on that is not the one read here.
    broken: bool,
    /// The class of the note-on last asked about.
    class: u8,
    /// Note-ons decided unmerged because they outlived the budget, counted as \[49\]
    pub forced: u64,
    /// Time the driver has spent waiting for the reader's next batch.
    pub waited: std::time::Duration,
}

impl Lookahead {
    /// A reader at the start of `stream`, which must be a second opening of the \[50\]
    pub fn new(cfg: &Config, stream: MidiStream) -> Self {
        Lookahead {
            reader: Some(Box::new(Reader::new(cfg, stream))),
            threaded: cfg.drain_threads > 0,
            across: false,
            run: None,
            batch: Vec::new(),
            at: 0,
            over: false,
            broken: false,
            class: 0,
            forced: 0,
            waited: std::time::Duration::ZERO,
        }
    }

    /// Merge across channels, under `Config::coalesce_channels`, what sounds for \[51\]
    pub(crate) fn set_tail(&mut self, tail: u64) {
        let reader = self.reader.as_mut().expect("a reader not yet running");
        reader.set_tail(tail);
        self.across = reader.across.is_some();
    }

    /// Whether note-ons are filed under classes at all.
    pub(crate) fn across(&self) -> bool {
        self.across
    }

    /// The class of the note-on `next_release` was last asked about.
    pub(crate) fn class(&self) -> u8 {
        self.class
    }

    /// Put the reader where a driver that has just loaded a saved state is: \[52\]
    pub(crate) fn resync(
        &mut self,
        stream_state: &[u8],
        pending: Option<(u64, Event)>,
        gates_state: &[u8],
        quiet: Option<QuietPairs>,
        place: Place,
    ) -> Result<()> {
        self.stop(true);
        self.batch.clear();
        self.at = 0;
        self.over = false;
        self.broken = false;
        let reader = self.reader.as_mut().expect("a stopped reader is back");
        reader.resync(stream_state, pending, gates_state, quiet, place)
    }

    /// Whether the driver has asked for a note-on this reader did not read.
    pub fn broken(&self) -> bool {
        self.broken
    }

    /// The release token of the driver's next note-on, which is on `ch` and \[53\]
    #[inline]
    pub fn next_release(&mut self, ch: u8, key: u8, vel: u8) -> Option<Token> {
        let who = check(GateTable::slot(ch, key), vel, 0);
        let next = if !self.threaded {
            self.reader.as_mut().expect("an inline reader").next_decision()
        } else if self.at < self.batch.len() {
            self.at += 1;
            Some(self.batch[self.at - 1])
        } else {
            self.refill()
        };
        let Some(e) = next else {
            // A note-on past the last one the reader read.
            self.broken = true;
            return None;
        };
        self.class = e.class();
        if e.check & WHO != who {
            self.broken = true;
            return None;
        }
        if e.check & FORCED != 0 {
            self.forced += 1;
            return Some(UNKNOWN);
        }
        (e.token != SOLO).then_some(e.token)
    }

    /// The next batch from the thread, which is started if it is not running, \[54\]
    #[cold]
    fn refill(&mut self) -> Option<Entry> {
        while !self.over {
            if self.run.is_none() {
                self.start();
            }
            let run = self.run.as_ref().expect("started");
            // A clock read a batch only, and only when the reader is behind.
            let ready = run.rx.try_recv().ok();
            let got = ready.map(Ok).unwrap_or_else(|| {
                let t = std::time::Instant::now();
                let b = run.rx.recv();
                self.waited += t.elapsed();
                b
            });
            match got {
                Ok(b) => {
                    let used = std::mem::replace(&mut self.batch, b.entries);
                    // The reader may have stopped; then it needs it no more.
                    let _ = run.back.send(used);
                    self.over = b.last;
                    if !self.batch.is_empty() {
                        self.at = 1;
                        return Some(self.batch[0]);
                    }
                    self.at = 0;
                }
                // [55]
                Err(_) => {
                    self.stop(true);
                    self.over = true;
                }
            }
        }
        None
    }

    fn start(&mut self) {
        let mut reader = self.reader.take().expect("a reader not yet running");
        let (tx, rx) = sync_channel::<Batch>(BATCHES);
        let (back, spent) = channel::<Vec<Entry>>();
        let stop = Arc::new(AtomicBool::new(false));
        let halt = stop.clone();
        let thread = std::thread::Builder::new()
            .name("kestrel-coalesce".into())
            .spawn(move || {
                loop {
                    let mut entries = spent.try_recv().unwrap_or_else(|_| Vec::with_capacity(BATCH));
                    entries.clear();
                    let mut last = false;
                    while entries.len() < BATCH {
                        match reader.next_decision() {
                            Some(e) => entries.push(e),
                            None => {
                                last = true;
                                break;
                            }
                        }
                    }
                    if halt.load(Ordering::Relaxed) || tx.send(Batch { entries, last }).is_err() || last {
                        return reader;
                    }
                }
            })
            .expect("a thread for the coalescing look-ahead");
        self.run = Some(Running { rx, back, stop, thread });
    }

    /// Stop the thread, if it runs, and take the reader back. A panic on it is \[56\]
    fn stop(&mut self, raise: bool) {
        let Some(run) = self.run.take() else { return };
        run.stop.store(true, Ordering::Relaxed);
        // A reader waiting to hand a batch over is woken by its queue closing.
        drop(run.rx);
        drop(run.back);
        match run.thread.join() {
            Ok(reader) => self.reader = Some(reader),
            Err(p) if raise && !std::thread::panicking() => std::panic::resume_unwind(p),
            Err(_) => {}
        }
    }
}

impl Drop for Lookahead {
    fn drop(&mut self) {
        self.stop(false);
    }
}

// ---- the driver's side: groups on one tick ------------------------------------

/// No leader, no note.
const NONE: u32 = u32::MAX;

/// What two note-ons must share, beside their previewed layers, to be one \[57\]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct GroupKey {
    /// `driver::note_pack`'s word.
    pub word: u64,
    pub release: Token,
    pub preset: u32,
    /// `NoteTune`: the key built on, and the cents' bits.
    pub tune_key: u8,
    pub tune_cents: u32,
    pub epoch: u32,
}

/// The first note-on of a group: the one that is built.
struct Leader {
    key: GroupKey,
    /// The slot's next older leader, or `NONE`.
    next: u32,
    slot: u32,
    /// Its previewed layers, in `Coalescer::layers`.
    layer0: u32,
    layers: u32,
    /// Its note in the driver's `notes`, or `NONE` if none was recorded.
    note: u32,
    /// Its candidates in the driver's `cands`, and their gains in \[58\]
    cand0: u32,
    cands: u32,
    gain0: u32,
    /// Its layers parked on the driver's deferred queue.
    deferred0: u32,
    deferred: u32,
    /// How many note-ons it stands for, and how many times its own gain they are.
    weight: u32,
    gain: f64,
    /// The class it is filed under, the next older leader of that class and key, and \[59\]
    class: u8,
    next_class: u32,
    opening: [u32; 3],
    /// The first one's ordinal on the slot, whether the rest run on from it with \[60\]
    ordinal: u32,
    run: bool,
    apart: bool,
    /// Whether its regions allow that: worked out when first asked.
    level: Option<bool>,
}

/// How a note-on joined a group: ending with it, or at a time of its own.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Joined {
    Together,
    Apart,
    /// At another velocity.
    Velocity,
    /// From another channel, at any velocity.
    Channel,
}

/// A note-on looking for a group. The rest of what it must share is `GroupKey`.
pub(crate) struct Folding<'a> {
    pub slot: usize,
    pub key: &'a GroupKey,
    pub prev: &'a [PreviewLayer],
    pub ordinal: u32,
    /// The most note-ons that end apart one voice may stand for.
    pub copies_max: u32,
    /// `Coalescer::look`'s class for it, where note-ons are filed, and its channel's \[61\]
    pub class: Option<u8>,
    pub opening: [u32; 3],
}

/// What the driver answers about a note-on's regions, asked only when all else fits.
pub(crate) trait Regions {
    /// They sit at full level until the release.
    fn level(&self) -> bool;
    /// Nothing in this one but the gain follows the velocity.
    fn velocity_is_gain(&self, region: u32) -> bool;
    /// They start at once, and are silent by the end of the tail the reader waits.
    fn over_in_time(&self) -> bool;
}

/// How many times the gain of layers `a` layers `b` are, if they are the same but for \[62\]
fn times(a: &[PreviewLayer], b: &[PreviewLayer], regions: &impl Regions, louder: bool) -> Option<f64> {
    if a.len() != b.len() || !a.iter().zip(b).all(|(a, b)| a.region == b.region && a.delay_frames == b.delay_frames) {
        return None;
    }
    let bits = |l: &PreviewLayer| (l.gain_l.to_bits(), l.gain_r.to_bits());
    if a.iter().zip(b).all(|(a, b)| bits(a) == bits(b)) {
        return Some(1.0);
    }
    if !louder || !b.iter().all(|l| regions.velocity_is_gain(l.region)) {
        return None;
    }
    let mut ratio = None;
    for (a, b) in a.iter().zip(b) {
        for (a, b) in [(a.gain_l as f64, b.gain_l as f64), (a.gain_r as f64, b.gain_r as f64)] {
            if a == 0.0 && b == 0.0 {
                continue;
            }
            let r = b / a;
            // One factor for every layer, to within a gain's own rounding.
            if !r.is_finite() || r <= 0.0 || ratio.is_some_and(|q: f64| (r - q).abs() > 1e-6 * q) {
                return None;
            }
            ratio.get_or_insert(r);
        }
    }
    ratio
}

/// A group as it closes, for the driver to weight what its leader built.
pub(crate) struct Closed<'a> {
    pub weight: u32,
    /// How many times the leader's gain they come to: `weight`, unless they were \[63\]
    pub gain: f32,
    /// They end apart: one voice, let go in shares.
    pub apart: bool,
    pub note: Option<usize>,
    pub cand0: usize,
    /// The opening gains of its candidates, in order from `cand0`.
    pub gains: &'a [(f32, f32)],
    pub deferred: std::ops::Range<usize>,
}

/// The driver's coalescing state: the reader, the channels' epochs, and the \[64\]
pub struct Coalescer {
    pub look: Lookahead,
    tick: u64,
    epoch: Vec<u32>,
    leaders: Vec<Leader>,
    /// Per slot, its newest open leader, chained through `Leader::next`.
    slot_head: Vec<u32>,
    /// The same by class and key, as `GateTable::slot` numbers them, chained through \[65\]
    class_head: Vec<u32>,
    /// `Config::coalesce_velocities`.
    velocities: bool,
    layers: Vec<PreviewLayer>,
    gains: Vec<(f32, f32)>,
}

impl Coalescer {
    pub fn new(cfg: &Config, stream: MidiStream) -> Self {
        Coalescer {
            look: Lookahead::new(cfg, stream),
            tick: u64::MAX,
            epoch: vec![0; CHANNELS],
            leaders: Vec::new(),
            slot_head: vec![NONE; CHANNELS * 128],
            class_head: vec![NONE; CHANNELS * 128],
            velocities: cfg.coalesce_velocities,
            layers: Vec::new(),
            gains: Vec::new(),
        }
    }

    /// An event, on one channel after the 31-EDO mapping, as the driver \[66\]
    #[inline]
    pub fn observe(&mut self, ev: &Event) {
        match *ev {
            Event::NoteOn { .. } | Event::NoteOff { .. } | Event::Tempo(_) | Event::Other => {}
            Event::Cc { ch, .. }
            | Event::Program { ch, .. }
            | Event::PitchBend { ch, .. }
            | Event::DrumPart { ch, .. }
            | Event::Tune { ch, .. } => {
                let e = &mut self.epoch[ch as usize];
                *e = e.wrapping_add(1);
            }
            Event::ResetParts | Event::KeyTune { .. } => {
                for e in &mut self.epoch {
                    *e = e.wrapping_add(1);
                }
            }
        }
    }

    #[inline]
    pub fn epoch(&self, ch: u8) -> u32 {
        self.epoch[ch as usize]
    }

    /// Whether the groups open are on `tick`. When they are not, the driver \[67\]
    #[inline]
    pub fn on_tick(&self, tick: u64) -> bool {
        self.tick == tick
    }

    #[inline]
    pub fn set_tick(&mut self, tick: u64) {
        self.tick = tick;
    }

    /// Whether any group is open.
    #[inline]
    pub fn any_open(&self) -> bool {
        !self.leaders.is_empty()
    }

    /// Take a note-on into the open group it is the same voice as, if there is \[68\]
    pub(crate) fn absorb(&mut self, note: &Folding, regions: &impl Regions) -> Option<Joined> {
        let &Folding { slot, key, prev, ordinal, copies_max, .. } = note;
        let layers = &self.layers;
        let theirs = |g: &Leader| &layers[g.layer0 as usize..(g.layer0 + g.layers) as usize];
        let mut l = self.slot_head[slot];
        while l != NONE {
            let g = &mut self.leaders[l as usize];
            let together = g.key.release == key.release && key.release != UNKNOWN;
            let next = g.run && ordinal == g.ordinal.wrapping_add(g.weight);
            // One that ends with the rest may leave a gap; one apart may not.
            let fits = if together && !g.apart { true } else { next && g.weight < copies_max };
            if fits && g.key == (GroupKey { release: g.key.release, ..*key }) {
                let same = times(theirs(g), prev, regions, false).is_some();
                let apart = g.apart || !together;
                if same && (!apart || *g.level.get_or_insert_with(|| regions.level())) {
                    let split = apart && !together;
                    g.weight += 1;
                    g.gain += 1.0;
                    g.run = next;
                    g.apart = apart;
                    return Some(if split { Joined::Apart } else { Joined::Together });
                }
            } else if self.velocities && together && !g.apart && g.key == (GroupKey { word: with_velocity(key.word, g.key.word), ..*key }) {
                if let Some(r) = times(theirs(g), prev, regions, true) {
                    g.weight += 1;
                    g.gain += r;
                    // Its copies are not equal, so none may end apart.
                    g.run = false;
                    return Some(Joined::Velocity);
                }
            }
            l = g.next;
        }
        let class = note.class.filter(|_| key.release != UNKNOWN)?;
        let mut l = self.class_head[GateTable::slot(class, slot as u8 & 127)];
        while l != NONE {
            let g = &mut self.leaders[l as usize];
            // [69]
            let mut like = GroupKey { word: with_channel(key.word, g.key.word), epoch: g.key.epoch, ..*key };
            if self.velocities {
                like.word = with_velocity(like.word, g.key.word);
            }
            if g.slot != slot as u32 && !g.apart && g.opening == note.opening && g.key == like {
                if let Some(r) = times(theirs(g), prev, regions, self.velocities).filter(|_| regions.over_in_time()) {
                    g.weight += 1;
                    g.gain += r;
                    // `weight` no longer counts ordinals of this slot.
                    g.run = false;
                    return Some(Joined::Channel);
                }
            }
            l = g.next_class;
        }
        None
    }

    /// The gains of a candidate a note-on that is about to lead has pushed.
    #[inline]
    pub fn push_gain(&mut self, gain_l: f32, gain_r: f32) {
        self.gains.push((gain_l, gain_r));
    }

    /// Where a leader's gains start, before its candidates are pushed.
    #[inline]
    pub fn gain_mark(&self) -> u32 {
        self.gains.len() as u32
    }

    /// Open a group led by a note-on the driver has just recorded.
    pub(crate) fn open(
        &mut self,
        folding: &Folding,
        note: Option<usize>,
        cands: std::ops::Range<usize>,
        gain0: u32,
        deferred: std::ops::Range<usize>,
    ) {
        let &Folding { slot, key, prev, ordinal, .. } = folding;
        let i = self.leaders.len() as u32;
        self.leaders.push(Leader {
            key: *key,
            next: self.slot_head[slot],
            slot: slot as u32,
            layer0: self.layers.len() as u32,
            layers: prev.len() as u32,
            note: note.map_or(NONE, |n| n as u32),
            cand0: cands.start as u32,
            cands: cands.len() as u32,
            gain0,
            deferred0: deferred.start as u32,
            deferred: deferred.len() as u32,
            weight: 1,
            gain: 1.0,
            class: 0,
            next_class: NONE,
            opening: folding.opening,
            ordinal,
            run: true,
            apart: false,
            level: None,
        });
        self.slot_head[slot] = i;
        if let Some(class) = folding.class {
            let head = &mut self.class_head[GateTable::slot(class, slot as u8 & 127)];
            let g = &mut self.leaders[i as usize];
            (g.class, g.next_class) = (class, *head);
            *head = i;
        }
        self.layers.extend_from_slice(prev);
    }

    /// Close every open group, handing each one that took a duplicate to `f`.
    pub(crate) fn close(&mut self, mut f: impl FnMut(&Closed)) {
        for g in &self.leaders {
            self.slot_head[g.slot as usize] = NONE;
            self.class_head[GateTable::slot(g.class, g.slot as u8 & 127)] = NONE;
            if g.weight > 1 {
                f(&Closed {
                    weight: g.weight,
                    gain: g.gain as f32,
                    apart: g.apart,
                    note: (g.note != NONE).then_some(g.note as usize),
                    cand0: g.cand0 as usize,
                    gains: &self.gains[g.gain0 as usize..(g.gain0 + g.cands) as usize],
                    deferred: g.deferred0 as usize..(g.deferred0 + g.deferred) as usize,
                });
            }
        }
        self.leaders.clear();
        self.layers.clear();
        self.gains.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi::MidiWriter;

    type Track = Vec<(u64, Vec<u8>)>;

    fn file(name: &str, tracks: Vec<Track>) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("kestrel_coalesce_unit");
        std::fs::create_dir_all(&dir).unwrap();
        let mut w = MidiWriter::new(480);
        for t in tracks {
            w.raw_track(t);
        }
        let p = dir.join(name);
        w.save(&p).unwrap();
        p
    }

    /// Every note-on's token, in order, as a driver would ask for them, and how \[70\]
    fn tokens_forced(cfg: &Config, path: &std::path::Path) -> (Vec<Option<Token>>, u64) {
        let run = |threads: usize| {
            let cfg = Config { drain_threads: threads, ..cfg.clone() };
            let mut look = Lookahead::new(&cfg, MidiStream::open(path).unwrap());
            assert_eq!(look.threaded, threads > 0);
            let mut s = MidiStream::open(path).unwrap();
            let mut out = Vec::new();
            while let Some((_, ev)) = s.next() {
                if let Event::NoteOn { ch, key, vel } = ev {
                    out.push(look.next_release(ch, key, vel));
                }
            }
            assert!(!look.broken());
            (out, look.forced)
        };
        let inline = run(0);
        assert!(inline == run(1), "the reader on its thread decided differently");
        inline
    }

    fn tokens(cfg: &Config, path: &std::path::Path) -> Vec<Option<Token>> {
        tokens_forced(cfg, path).0
    }

    fn start(cfg: &Config) -> Place {
        Place { controls: Vec::new(), clock: TempoClock::new(crate::midi::Division::Ppq(480), cfg.sample_rate) }
    }

    fn on(t: u64, key: u8, vel: u8) -> (u64, Vec<u8>) {
        (t, vec![0x90, key, vel])
    }

    fn off(t: u64, key: u8) -> (u64, Vec<u8>) {
        (t, vec![0x80, key, 0])
    }

    /// A note alone on its slot on its tick is decided at the end of the tick, \[71\]
    #[test]
    fn tokens_pair_as_the_gate_table_does() {
        let p = file(
            "pair.mid",
            vec![
                vec![on(0, 60, 100), off(100, 60), on(0, 62, 100), off(50, 62)],
                vec![on(0, 60, 100), off(120, 60)],
            ],
        );
        let t = tokens(&Config::default(), &p);
        // Track 0's events on tick 0 come first: 60, 62, then track 1's 60.
        assert_eq!(t, vec![Some(100), None, Some(120)]);
    }

    /// The pedal holds the note-offs of both, and they are published at the \[72\]
    #[test]
    fn the_pedal_publishes_at_its_lift() {
        let p = file(
            "pedal.mid",
            vec![vec![
                on(0, 60, 100),
                on(0, 60, 100),
                (10, vec![0xB0, 64, 127]),
                off(20, 60),
                off(30, 60),
                (40, vec![0xB0, 64, 0]),
                on(50, 61, 90),
                on(50, 61, 90),
                off(60, 61),
                (60, vec![0xB0, 64, 127]),
                off(60, 61),
                (90, vec![0xB0, 64, 0]),
            ]],
        );
        assert_eq!(tokens(&Config::default(), &p), vec![Some(40), Some(40), Some(60), Some(90)]);
    }

    /// Held to the end: the end-of-file release. Past the budget: forced.
    #[test]
    fn the_end_of_the_file_and_the_budget() {
        let mut ev = vec![on(0, 60, 100), on(0, 60, 100)];
        for i in 0..20u64 {
            ev.push(on(10 + i, 70, 80));
            ev.push(off(11 + i, 70));
        }
        let p = file("eof.mid", vec![ev]);
        let t = tokens(&Config::default(), &p);
        assert_eq!(&t[..2], &[Some(EOF), Some(EOF)]);
        assert!(t[2..].iter().all(|t| t.is_none()));
        let cfg = Config { coalesce_budget: 56, ..Config::default() };
        let mut look = Lookahead::new(&cfg, MidiStream::open(&p).unwrap());
        assert_eq!(look.next_release(0, 60, 100), Some(UNKNOWN), "held past the budget");
        assert_eq!(look.next_release(0, 60, 100), Some(UNKNOWN));
        assert_eq!(look.forced, 2);
    }

    /// The ring against `VecDeque` as the model, from a number near the end of \[73\]
    #[test]
    fn the_ring_is_a_queue() {
        let mut q = Ring::new();
        q.head = u32::MAX as u64 - 50_000;
        let mut m: VecDeque<(u32, u32)> = VecDeque::new();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let (mut next, mut most) = (0u32, 0);
        for round in 0..100 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let grow = if round < 30 { 6 } else { 1 };
            for _ in 0..(x >> 33) as usize % (grow * RING_MIN) {
                q.push_back(Entry { token: next, check: !next });
                m.push_back((next, !next));
                next += 1;
            }
            if !m.is_empty() {
                let i = x as usize % m.len();
                m[i].0 ^= 1 << 31;
                q.set((q.head + i as u64) as u32, Entry { token: m[i].0, check: m[i].1 });
            }
            for _ in 0..((x >> 13) as usize % (3 * RING_MIN)).min(m.len()) {
                let e = q.front().unwrap();
                assert_eq!((e.token, e.check), m.pop_front().unwrap());
                q.pop_front();
            }
            q.shrink();
            most = most.max(q.buf.len());
            assert_eq!(q.len, m.len());
            assert!(q.buf.len() <= (8 * q.len).max(2 * RING_MIN), "{} for {}", q.buf.len(), q.len);
            for (i, v) in m.iter().enumerate().step_by(997) {
                let e = q.get((q.head + i as u64) as u32);
                assert_eq!((e.token, e.check), *v, "round {round}, index {i}");
            }
        }
        assert!(q.head > u32::MAX as u64 && most > 4 * RING_MIN && q.buf.len() < most);
    }

    /// What the budget counts, event by event, on a file worked by hand: 8 \[74\]
    #[test]
    fn the_budget_counts_what_is_held() {
        assert_eq!((ENTRY_BYTES, RUN_BYTES), (8, 12));
        let p = file(
            "budget.mid",
            vec![vec![
                on(0, 60, 100),
                on(0, 60, 100),
                on(10, 70, 80),
                off(11, 70),
                on(12, 70, 80),
                off(13, 70),
                off(20, 60),
                off(20, 60),
            ]],
        );
        let mut r = Reader::new(&Config::default(), MidiStream::open(&p).unwrap());
        let mut seen = Vec::new();
        while r.step() {
            seen.push(r.pending.bytes());
        }
        // [75]
        assert_eq!(&seen[..8], &[8, 28, 36, 36, 44, 44, 32, 32]);
        assert!(seen[8..].iter().all(|&b| b == 32), "{seen:?}");
    }

    /// Forced or released, a run gives its bytes back once: after every decision \[76\]
    #[test]
    fn a_forced_note_on_gives_its_bytes_back() {
        let dir = std::env::temp_dir().join("kestrel_coalesce_unit");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("forced.mid");
        crate::testkit::layered_midi(&p, 6, 300, 79).unwrap();
        let cfg = Config { coalesce_budget: 400, ..Config::default() };
        let mut r = Reader::new(&cfg, MidiStream::open(&p).unwrap());
        let mut forced = 0;
        while let Some(e) = r.next_decision() {
            forced += (e.check & FORCED != 0) as u32;
            let f = &r.pending.fifo;
            let runs = (0..f.len as u64).map(|i| f.get((f.head + i) as u32)).filter(|e| e.token == OPEN && e.check & RUN != 0);
            assert_eq!(r.pending.runs, runs.count() as u64);
            assert!(r.pending.bytes() < 400 + ENTRY_BYTES + 2 * RUN_BYTES);
        }
        assert!(forced > 100, "only {forced} forced");
        assert_eq!(r.pending.runs, 0);
        let _ = std::fs::remove_file(&p);
    }

    /// A release past the ticks a token holds is unmerged, not mistaken for an \[77\]
    #[test]
    fn a_release_past_the_last_token_is_not_merged() {
        assert_eq!(released_on(7), 7);
        assert_eq!(released_on(SKIPPED as u64 - 1), SKIPPED - 1);
        for t in [SKIPPED as u64, EOF as u64, SOLO as u64, OPEN as u64, 1 << 32, (1 << 32) + 7] {
            assert_eq!(released_on(t), SOLO);
        }
    }

    /// A note-on the reader did not read is an error, not a guess, wherever the \[78\]
    #[test]
    fn a_driver_out_of_step_is_caught() {
        let p = file("step.mid", vec![vec![on(0, 60, 100), off(10, 60)]]);
        for threads in [0, 1] {
            let cfg = Config { drain_threads: threads, ..Config::default() };
            let mut look = Lookahead::new(&cfg, MidiStream::open(&p).unwrap());
            assert_eq!(look.next_release(0, 61, 100), None);
            assert!(look.broken());
            let mut look = Lookahead::new(&cfg, MidiStream::open(&p).unwrap());
            look.next_release(0, 60, 100);
            assert!(!look.broken());
            look.next_release(0, 60, 100);
            assert!(look.broken(), "a note-on past the end of the file");
        }
    }

    /// Black MIDI's layering, many batches long, with the budget small enough \[79\]
    #[test]
    fn the_reader_on_its_thread_decides_what_it_does_inline() {
        let dir = std::env::temp_dir().join("kestrel_coalesce_unit");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("threaded.mid");
        crate::testkit::layered_midi(&p, 6, 3_000, 77).unwrap();
        let mut merged = 0;
        let whole = crate::config::COALESCE_BUDGET_DEFAULT;
        for budget in [20, 100, 4_000, whole] {
            let cfg = Config { coalesce_budget: budget, ..Config::default() };
            let (t, forced) = tokens_forced(&cfg, &p);
            assert!(t.len() > 3 * BATCH, "{} note-ons is not several batches", t.len());
            assert_eq!(forced > 0, budget < whole, "budget {budget}: {forced} forced");
            merged = merged.max(t.iter().filter(|t| t.is_some()).count());
        }
        assert!(merged > 10_000, "only {merged} note-ons could merge");
        let _ = std::fs::remove_file(&p);
    }

    /// The reader has the gate table's rules in a layout of its own, so they are \[80\]
    #[test]
    fn the_pairing_is_the_gate_tables() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let (mut merged, mut same_tick) = (0, 0);
        for round in 0..400 {
            let mut t = 0;
            let mut track = Vec::new();
            for _ in 0..400 {
                t += [0, 0, 0, 1, 7][next(5) as usize];
                let (ch, key) = (next(2) as u8, 60 + next(3) as u8);
                // Some struck several times over, which wait as one run.
                if next(8) == 0 {
                    for _ in 0..next(4) {
                        track.push((t, vec![0x90 | ch, key, 90]));
                    }
                }
                track.push(match next(20) {
                    0..=8 => (t, vec![0x90 | ch, key, 90 + next(2) as u8]),
                    9..=15 => (t, vec![0x80 | ch, key, 0]),
                    16 => (t, vec![0xB0 | ch, 64, 127 * next(2) as u8]),
                    17 => (t, vec![0xB0 | ch, 66, 127 * next(2) as u8]),
                    _ if next(3) > 0 => (t, vec![0xE0 | ch, 0, 64]),
                    _ => (t, vec![0xB0 | ch, [120, 121, 123, 126][next(4) as usize], 0]),
                });
            }
            let p = file("pairing.mid", vec![track]);
            let cfg = Config { drain_threads: 0, ..Config::default() };

            let mut gates = GateTable::new(&cfg);
            gates.grow(CHANNELS);
            let mut reader = Reader::new(&cfg, MidiStream::open(&p).unwrap());
            // (slot, ordinal, tick struck, tick released)
            let mut notes: Vec<(usize, u32, u64, u64)> = Vec::new();
            let mut s = MidiStream::open(&p).unwrap();
            while let Some((tick, ev)) = s.next() {
                match ev {
                    Event::NoteOn { ch, key, .. } => {
                        notes.push((GateTable::slot(ch, key), gates.note_on(ch, key, 0), tick, u64::MAX));
                    }
                    Event::NoteOff { ch, key } => gates.note_off(ch, key, 0),
                    Event::Cc { ch, num, val } => match num {
                        64 => gates.set_sustain(ch, val >= 64, 0),
                        66 => gates.set_sostenuto(ch, val >= 64, 0),
                        120 => gates.all_sound_off(ch, 0),
                        121 => gates.reset_controllers(ch, 0),
                        123..=127 => gates.all_notes_off(ch, 0),
                        _ => {}
                    },
                    _ => {}
                }
                for n in &mut notes {
                    if n.3 == u64::MAX && gates.counts(n.0)[1] >= n.1 {
                        n.3 = tick;
                    }
                }
                assert!(reader.step());
                for slot in 0..256 {
                    let s = &reader.pairs.slots[slot];
                    let [on, off, pending, sost] = gates.counts(slot);
                    assert_eq!([s.on, s.off, s.pending, s.sost], [on, off, pending, sost], "round {round}, slot {slot}, {ev:?}");
                    // [81]
                    assert!(off + pending + sost <= on, "round {round}, slot {slot}, {ev:?}: {:?}", gates.counts(slot));
                }
                for ch in 0..2u8 {
                    let p = reader.pairs.pedals[ch as usize];
                    assert_eq!((p & SUSTAIN != 0, p & SOSTENUTO != 0), gates.pedals(ch), "round {round}, {ev:?}");
                }
            }
            for (i, n) in notes.iter().enumerate() {
                let alone = notes.iter().enumerate().all(|(j, m)| i == j || (m.0, m.2) != (n.0, n.2));
                let want = if alone { SOLO } else if n.3 == u64::MAX { EOF } else { n.3 as Token };
                assert_eq!(reader.next_decision().unwrap().token, want, "round {round}, note-on {i}: {n:?}");
                merged += !alone as u32;
                same_tick += (!alone && n.2 == n.3) as u32;
            }
            assert!(reader.next_decision().is_none());
        }
        assert!(merged > 10_000 && same_tick > 300, "{merged} not alone, {same_tick} released on their own tick");
    }

    /// A reader stopped with tails still to end, and put back at the start, forgets \[82\]
    #[test]
    fn tails_do_not_outlive_a_resync() {
        let part = |ch: u8| -> Track {
            (0..4_000u64)
                .flat_map(|i| {
                    // Now dense enough for the budget to run out inside a tail, now not.
                    let (key, at) = (40 + (i % 50) as u8, i / 500 * 4_500 + i % 500 * if i / 500 % 2 == 0 { 3 } else { 9 });
                    [(at, vec![0x90 | ch, key, 100]), (at + 9, vec![0x80 | ch, key, 0])]
                })
                .collect()
        };
        let moves = (0..72u64).map(|i| (i * 500, vec![0xB1, 7, 90 + 10 * (i / 2 % 2) as u8])).collect();
        let p = file("tails.mid", vec![part(0), part(1), part(2), moves]);
        // Inline, so that it is stopped where it was asked and not at the file's end.
        let cfg = Config { coalesce_channels: true, coalesce_budget: 1_500, drain_threads: 0, ..Config::default() };
        let new = || {
            let mut look = Lookahead::new(&cfg, MidiStream::open(&p).unwrap());
            look.set_tail(9_600);
            assert!(look.across());
            look
        };
        let take = |look: &mut Lookahead, n: usize| {
            let mut s = MidiStream::open(&p).unwrap();
            let mut out = Vec::new();
            while out.len() < n {
                let Some((_, ev)) = s.next() else { break };
                if let Event::NoteOn { ch, key, vel } = ev {
                    out.push((look.next_release(ch, key, vel), look.class()));
                }
            }
            assert!(!look.broken());
            out
        };
        let whole = take(&mut new(), 12_000);
        let filed = |c: u8, a: u8| whole.iter().skip(c as usize).step_by(3).filter(|w| w.1 == a).count();
        assert_eq!(filed(0, 0), 4_000, "the first channel waits for nothing");
        let n = [filed(1, 0), filed(1, 1), filed(2, 0), filed(2, 2)];
        assert!(n.iter().all(|&n| n > 300), "{n:?}");
        let mut look = new();
        take(&mut look, 5_000);
        let mut e = crate::snap::Enc::new();
        MidiStream::open(&p).unwrap().save_state(&mut e).unwrap();
        let mut g = crate::snap::Enc::new();
        GateTable::new(&cfg).save_state(&mut g);
        look.resync(e.as_bytes(), None, g.as_bytes(), None, start(&cfg)).unwrap();
        assert!(take(&mut look, 12_000) == whole, "a resynced reader decided differently");
    }

    /// A burst far past the budget, all of it inside one tail: what waits there is \[83\]
    #[test]
    fn tails_are_held_to_the_budget() {
        // Two channels alike but for their volume, 40,000 note-ons in 2,000 ticks.
        let part = |ch: u8| -> Track {
            (0..20_000u64)
                .flat_map(|i| {
                    let (key, at) = (30 + (i % 60) as u8, i / 10);
                    [(at, vec![0x90 | ch, key, 100]), (at + 6, vec![0x80 | ch, key, 0])]
                })
                .collect()
        };
        let moves = (0..40u64).map(|i| (i * 100, vec![0xB1, 7, 90 + 10 * (i / 2 % 2) as u8])).collect();
        let p = file("burst.mid", vec![part(0), part(1), moves]);
        let budget = 256 << 10;
        let cfg = Config { coalesce_channels: true, coalesce_budget: budget, ..Config::default() };
        let mut r = Reader::new(&cfg, MidiStream::open(&p).unwrap());
        r.set_tail(1 << 20);
        let (mut most, mut waited, mut spent) = (0, 0, 0);
        while r.next_decision().is_some() {
            let p = &r.pending;
            most = most.max(4 * p.due.numbers.capacity() as u64);
            waited = waited.max(p.waits);
            spent = spent.max(p.due.numbers.len() as u64 - p.waits);
            let held = p.due.numbers.iter().filter(|&&n| past_head(n, p.fifo.head) >= 0).count() as u64;
            assert_eq!(held, p.waits);
            assert_eq!(p.due.ends.iter().map(|e| e.1).sum::<u64>(), p.due.numbers.len() as u64);
        }
        assert!(waited > 5_000 && spent > 1_000, "{waited} waited at once, {spent} spent among them");
        assert!(most <= waited * DUE_BYTES && most <= budget, "{most} bytes for {waited} waiting");
        r.pending.due.sweep(r.pending.fifo.head);
        assert!(r.pending.due.numbers.capacity() <= 1024);
    }

    /// A driver that goes, or resumes somewhere else, while its reader is \[84\]
    #[test]
    fn a_reader_running_ahead_is_stopped_and_resynced() {
        let dir = std::env::temp_dir().join("kestrel_coalesce_unit");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("stopped.mid");
        crate::testkit::layered_midi(&p, 6, 3_000, 78).unwrap();
        let cfg = Config::default();
        let first = |look: &mut Lookahead, s: &mut MidiStream, n: usize| {
            let mut out = Vec::new();
            while out.len() < n {
                let Some((_, ev)) = s.next() else { break };
                if let Event::NoteOn { ch, key, vel } = ev {
                    out.push(look.next_release(ch, key, vel));
                }
            }
            out
        };
        // Dropped with its queue full.
        let mut look = Lookahead::new(&cfg, MidiStream::open(&p).unwrap());
        let mut s = MidiStream::open(&p).unwrap();
        let a = first(&mut look, &mut s, 10);
        std::thread::sleep(std::time::Duration::from_millis(50));
        drop(look);
        // Resynced to the start while running: the same tokens again.
        let mut look = Lookahead::new(&cfg, MidiStream::open(&p).unwrap());
        let mut s = MidiStream::open(&p).unwrap();
        let mut e = crate::snap::Enc::new();
        s.save_state(&mut e).unwrap();
        let fresh = GateTable::new(&cfg);
        let mut g = crate::snap::Enc::new();
        fresh.save_state(&mut g);
        assert_eq!(first(&mut look, &mut s, 10), a);
        look.resync(e.as_bytes(), None, g.as_bytes(), None, start(&cfg)).unwrap();
        let mut s = MidiStream::open(&p).unwrap();
        assert_eq!(first(&mut look, &mut s, 10), a);
        assert!(!look.broken());

        // [85]
        let cfg = Config { coalesce_budget: 100, ..Config::default() };
        let mut look = Lookahead::new(&cfg, MidiStream::open(&p).unwrap());
        let mut s = MidiStream::open(&p).unwrap();
        let whole = first(&mut look, &mut s, 2_000);
        assert!(look.forced > 0, "a budget of 100 bytes forced nothing");
        let mut look = Lookahead::new(&cfg, MidiStream::open(&p).unwrap());
        let mut s = MidiStream::open(&p).unwrap();
        let mut e = crate::snap::Enc::new();
        s.save_state(&mut e).unwrap();
        let fresh = GateTable::new(&cfg);
        let mut g = crate::snap::Enc::new();
        fresh.save_state(&mut g);
        first(&mut look, &mut s, 700);
        std::thread::sleep(std::time::Duration::from_millis(50));
        look.resync(e.as_bytes(), None, g.as_bytes(), None, start(&cfg)).unwrap();
        let mut s = MidiStream::open(&p).unwrap();
        assert_eq!(first(&mut look, &mut s, 2_000), whole);
        let _ = std::fs::remove_file(&p);
    }
}
