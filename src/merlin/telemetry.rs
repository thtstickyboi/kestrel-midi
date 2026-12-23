// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Internal contract for parsed, GPU key-major renders. One producer per \[1\]

use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const PASS_CAP: usize = 2048;

fn micros(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Adapter {
    pub vendor_id: u32,
    pub device_id: u32,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Prepass {
    pub events: u64,
    pub note_ons: u64,
    pub scan_us: u64,
    pub store_bytes_events: Option<(u64, u64)>,
}

/// Independent host timers. Some intervals overlap or contain others.
#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct HostTimes {
    pub parser_wait_us: u64,
    pub bin_us: u64,
    pub plan_us: u64,
    pub packer_wait_us: u64,
    pub pack_us: u64,
    pub device_queue_wait_us: u64,
    pub device_thread_idle_us: u64,
    pub staging_throttle_us: u64,
    pub convolution_us: u64,
    pub direct_within_convolution_us: u64,
}

/// Only populated from KmGpu's timestamp queries, in DeviceTimes.secs order.
#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct GpuTimes {
    /// Intervals skipped because the timestamp query set was full.
    pub omitted_intervals: u64,
    pub spectra_us: u64,
    pub direct_us: u64,
    pub convolution_us: u64,
    pub heads_us: u64,
    pub master_growth_us: u64,
    pub key_clears_us: u64,
    pub sustains_us: u64,
    pub filters_mix_carry_us: u64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct RenderTotals {
    pub render_us: u64,
    pub windows_ended: u64,
    pub transforms: u64,
    pub peak_group_records: u64,
    pub split_records: u64,
    pub unsupported_flags: u32,
    pub warped_notes: Option<u64>,
    pub filter_unfollowed_notes: Option<u64>,
    pub host: HostTimes,
    pub gpu: Option<GpuTimes>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Timed<T> {
    pub at_us: u64,
    pub data: T,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Pass {
    pub seq: u64,
    pub at_us: u64,
    pub key: u8,
    pub elapsed_us: u64,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(crate) struct KeyStats {
    pub reports: u64,
    pub max_us: u64,
}

#[derive(Debug)]
struct Pending {
    keys: [KeyStats; 128],
    reports: u64,
    detail_lost: u64,
    detail: Vec<Pass>,
}

/// Milestones and counts are cumulative. Only detail is drained.
#[derive(Debug, Serialize)]
pub(crate) struct Reading {
    pub at_us: u64,
    pub adapter: Option<Adapter>,
    pub arming_us: Option<u64>,
    pub prepass: Option<Timed<Prepass>>,
    pub rendered: Option<Timed<RenderTotals>>,
    pub mastering_us: Option<u64>,
    pub reports: u64,
    pub detail_lost: u64,
    pub detail: Vec<Pass>,
    pub keys: Vec<(u8, KeyStats)>,
}

#[derive(Debug)]
pub(crate) struct Telemetry {
    start: Instant,
    profile: bool,
    adapter: OnceLock<Adapter>,
    arming: OnceLock<u64>,
    prepass: OnceLock<Timed<Prepass>>,
    rendered: OnceLock<Timed<RenderTotals>>,
    mastering: OnceLock<u64>,
    pending: Mutex<Pending>,
    // Read by the watchdog without taking the detail lock.
    pub(super) activity: AtomicU64,
    pub(crate) parser_steps: AtomicU64,
}

impl Telemetry {
    pub(crate) fn new(profile: bool) -> Self {
        Self {
            start: Instant::now(),
            activity: AtomicU64::new(0),
            parser_steps: AtomicU64::new(0),
            profile,
            adapter: OnceLock::new(),
            arming: OnceLock::new(),
            prepass: OnceLock::new(),
            rendered: OnceLock::new(),
            mastering: OnceLock::new(),
            pending: Mutex::new(Pending {
                keys: [KeyStats::default(); 128],
                reports: 0,
                detail_lost: 0,
                detail: Vec::with_capacity(if profile { PASS_CAP } else { 0 }),
            }),
        }
    }

    pub(crate) fn now_us(&self) -> u64 {
        micros(self.start.elapsed())
    }

    pub(crate) fn adapter(&self, vendor_id: u32, device_id: u32) {
        let _ = self.adapter.set(Adapter {
            vendor_id,
            device_id,
        });
    }

    pub(crate) fn arming(&self) {
        let _ = self.arming.set(self.now_us());
    }

    pub(crate) fn prepass(&self, data: Prepass) {
        let _ = self.prepass.set(Timed {
            at_us: self.now_us(),
            data,
        });
    }

    pub(crate) fn rendered(&self, data: RenderTotals) {
        let _ = self.rendered.set(Timed {
            at_us: self.now_us(),
            data,
        });
    }

    pub(crate) fn mastering(&self) {
        let _ = self.mastering.set(self.now_us());
    }

    /// One packer report, never a GPU completion. No allocation or I/O here.
    pub(crate) fn pass(&self, key: u8, elapsed: Duration) {
        let elapsed_us = micros(elapsed);
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let Some(k) = p.keys.get_mut(usize::from(key)) else {
            return;
        };
        k.reports += 1;
        k.max_us = k.max_us.max(elapsed_us);
        p.reports += 1;
        self.activity.fetch_add(1, Ordering::Relaxed);
        if self.profile {
            if p.detail.len() < PASS_CAP {
                let seq = p.reports;
                p.detail.push(Pass {
                    seq,
                    at_us: self.now_us(),
                    key,
                    elapsed_us,
                });
            } else {
                p.detail_lost += 1;
            }
        }
    }

    /// One reader, typically once a second and once after the render returns. \[2\]
    pub(crate) fn take(&self) -> Reading {
        let mut detail = Vec::with_capacity(if self.profile { PASS_CAP } else { 0 });
        let (keys, reports, detail_lost) = {
            let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::swap(&mut detail, &mut p.detail);
            (p.keys, p.reports, p.detail_lost)
        };
        let mastering_us = self.mastering.get().copied();
        let rendered = self.rendered.get().copied();
        let prepass = self.prepass.get().copied();
        let arming_us = self.arming.get().copied();
        Reading {
            at_us: self.now_us(),
            adapter: self.adapter.get().copied(),
            arming_us,
            prepass,
            rendered,
            mastering_us,
            reports,
            detail_lost,
            detail,
            keys: keys
                .into_iter()
                .enumerate()
                .filter(|(_, k)| k.reports != 0)
                .map(|(i, k)| (i as u8, k))
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_keys_have_one_row_and_distinct_passes() {
        let t = Telemetry::new(true);
        for ms in [290, 210, 0, 290, 340, 50, 0, 0, 0, 0, 0, 0, 0, 10] {
            t.pass(105, Duration::from_millis(ms));
        }
        let first = t.take();
        assert_eq!(
            (first.keys.len(), first.keys[0].0, first.keys[0].1.max_us),
            (1, 105, 340_000)
        );
        assert_eq!(
            (first.reports, first.detail.len(), first.detail_lost),
            (14, 14, 0)
        );
        assert_eq!(first.detail[4].seq, 5);
        let second = t.take();
        assert!(second.detail.is_empty());
        assert_eq!(second.keys[0].1.reports, 14);
    }

    #[test]
    fn slow_reader_loses_detail_only() {
        let t = Telemetry::new(true);
        for us in 1..=PASS_CAP as u64 + 7 {
            t.pass(60, Duration::from_micros(us));
        }
        let r = t.take();
        assert_eq!((r.detail.len(), r.detail_lost), (PASS_CAP, 7));
        assert_eq!(r.keys[0].1.max_us, PASS_CAP as u64 + 7);
        t.pass(60, Duration::ZERO);
        assert_eq!(t.take().detail[0].seq, PASS_CAP as u64 + 8);
    }

    #[test]
    fn short_run_retains_milestones_and_large_counts() {
        let t = Telemetry::new(false);
        t.adapter(0x10de, 0x2d59);
        t.arming();
        t.prepass(Prepass {
            events: 5_488_179_437,
            note_ons: 2_743_315_329,
            scan_us: 15_580_000,
            store_bytes_events: None,
        });
        t.pass(0, Duration::ZERO);
        t.mastering();
        let r = t.take();
        assert_eq!(r.prepass.unwrap().data.events, 5_488_179_437);
        assert!(r.arming_us.unwrap() <= r.mastering_us.unwrap());
        assert!(r.rendered.is_none());
        assert_eq!((r.reports, r.detail.len(), r.detail_lost), (1, 0, 0));
        assert!(t.take().prepass.is_some());
    }
}
