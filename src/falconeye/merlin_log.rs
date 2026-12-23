// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A key-major render can spend minutes in its first block. One reader per \[1\]

use super::renderlog;
use crate::gpu::vram::VramWatch;
use crate::merlin::progress::{MerlinProgress, Stage};
use crate::merlin::telemetry::{Reading, Telemetry};
use crate::session::{Summary, Tick};
use serde::Serialize;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

#[derive(Clone, Copy, Debug, Serialize)]
struct Output {
    blocks: u64,
    audio_secs: f64,
    peak_before_clamp: Option<f32>,
    clipped_samples: Option<u64>,
}

#[derive(Serialize)]
struct Event<'a, T> {
    v: u8,
    source: &'static str,
    seq: u64,
    at_us: u64,
    kind: &'static str,
    data: &'a T,
}

struct Sidecar {
    file: Option<File>,
    seq: u64,
}

fn sidecar_path(path: &Path) -> std::path::PathBuf {
    path.with_extension("merlin.jsonl")
}

// [2]
pub(super) fn prune_companion(log: &Path) {
    let path = sidecar_path(log);
    let prefix = br#"{"v":1,"source":"kestrel.merlin","seq":1,"at_us":0,"kind":"start","#;
    let mut buf = [0; 128];
    if path.symlink_metadata().is_ok_and(|m| m.is_file())
        && File::open(&path)
            .and_then(|mut f| f.read_exact(&mut buf[..prefix.len()]))
            .is_ok()
        && buf[..prefix.len()] == prefix[..]
    {
        let _ = std::fs::remove_file(path);
    }
}

impl Sidecar {
    fn open(log: &Path, profile: bool, offset: u64) -> Self {
        let mut s = Self { file: None, seq: 0 };
        if profile {
            match File::create_new(sidecar_path(log)) {
                Ok(file) => s.file = Some(file),
                Err(e) => {
                    renderlog::note("WARN", &format!("Merlin JSONL unavailable ({})", e.kind()))
                }
            }
            s.emit(
                "start",
                0,
                &serde_json::json!({"profile":true,"log_offset_us":offset}),
            );
        }
        s
    }

    fn emit(&mut self, kind: &'static str, at_us: u64, data: &impl Serialize) {
        let Some(file) = &mut self.file else { return };
        self.seq += 1;
        let event = Event {
            v: 1,
            source: "kestrel.merlin",
            seq: self.seq,
            at_us,
            kind,
            data,
        };
        let result = serde_json::to_vec(&event)
            .map_err(std::io::Error::other)
            .and_then(|mut line| {
                line.push(b'\n');
                file.write_all(&line)
            });
        if let Err(e) = result {
            self.file = None;
            renderlog::note("WARN", &format!("Merlin JSONL stopped ({})", e.kind()));
        }
    }
}

struct Writer {
    progress: Arc<MerlinProgress>,
    telemetry: Arc<Telemetry>,
    output: Arc<Mutex<Option<Output>>>,
    sidecar: Sidecar,
    vram: Option<VramWatch>,
    profile: bool,
    milestones: [bool; 4],
    last_block: u64,
}

impl Writer {
    fn sample(&mut self, final_read: bool) -> Reading {
        let r = self.telemetry.take();
        let m = self.progress.snapshot();
        if let Some(a) = r.adapter.filter(|_| !final_read && self.vram.is_none()) {
            self.vram = Some(VramWatch::start(a.vendor_id, a.device_id));
        }
        let mem = self.vram.as_ref().and_then(VramWatch::latest);
        let output = *self.output.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(us) = r.arming_us.filter(|_| !self.milestones[0]) {
            self.milestones[0] = true;
            renderlog::note("MERLIN", &format!("arming at +{:.3}s", us as f64 / 1e6));
            self.sidecar.emit("arming", us, &());
        }
        if let Some(p) = r.prepass.filter(|_| !self.milestones[1]) {
            self.milestones[1] = true;
            renderlog::note(
                "MERLIN",
                &format!(
                    "rendering at +{:.3}s | {} events, {} note-ons",
                    p.at_us as f64 / 1e6,
                    p.data.events,
                    p.data.note_ons
                ),
            );
            self.sidecar.emit("prepass", p.at_us, &p.data);
        }
        for pass in &r.detail {
            self.sidecar.emit("pass", pass.at_us, pass);
        }
        if let Some(t) = r.rendered.filter(|_| !self.milestones[2]) {
            self.milestones[2] = true;
            let d = t.data;
            let clocks = match d.gpu {
                Some(g) if g.omitted_intervals > 0 => "partial",
                Some(_) => "collected",
                None if self.profile => "unavailable",
                None => "not requested (enable --profile)",
            };
            renderlog::note("MERLIN", &format!(
                "rendered in {:.3}s | {} windows ended, {} transforms | host staging throttle {:.3}s | GPU timestamps {clocks}",
                d.render_us as f64 / 1e6, d.windows_ended, d.transforms, d.host.staging_throttle_us as f64 / 1e6,
            ));
            self.sidecar.emit("rendered", t.at_us, &d);
        }
        if let Some(us) = r.mastering_us.filter(|_| !self.milestones[3]) {
            self.milestones[3] = true;
            renderlog::note(
                "MERLIN",
                &format!(
                    "mastering at +{:.3}s | {} blocks in master",
                    us as f64 / 1e6,
                    m.master_blocks
                ),
            );
            self.sidecar.emit("mastering", us, &m.master_blocks);
        }
        let parser_steps = self.telemetry.parser_steps.load(std::sync::atomic::Ordering::Relaxed);
        let mut status = match m.stage {
            Stage::Waiting => "waiting for the key parser".to_owned(),
            Stage::Arming => format!(
                "arming | {} of {} bytes, {} note-ons",
                m.pre_bytes, m.pre_total, m.pre_notes
            ),
            Stage::Rendering => {
                let key = m.key.map_or_else(|| "-".into(), |k| k.to_string());
                let mut line = format!(
                    "rendering | key {key}, {} of {} keys reported done | {parser_steps} parser steps, {} window parts, {} packer reports | {:.1}% estimated",
                    m.keys_done, m.keys_total, m.windows, r.reports, m.overall * 100.0
                );
                if let Some(f) = m.device_busy {
                    line.push_str(&format!(" | device thread had work {:.1}%", 100.0 * f));
                }
                line
            }
            Stage::Mastering => match output {
                Some(o) => format!(
                    "mastering | {:.2}s audio, {} blocks written",
                    o.audio_secs, o.blocks
                ),
                None => "mastering | awaiting first output block".to_owned(),
            },
        };
        if let Some(bytes) = mem.and_then(|v| v.process_used) {
            status.push_str(&format!(" | process VRAM {} MiB", bytes >> 20));
        }
        renderlog::note("AT", &status);
        if self.sidecar.file.is_some() {
            self.sidecar.emit(
                "sample",
                r.at_us,
                &serde_json::json!({
                    "progress":m, "parser_steps":parser_steps, "reports":r.reports,"detail_lost":r.detail_lost,
                    "adapter":r.adapter,"vram_bytes":mem
                }),
            );
        }
        if let Some(o) = output.filter(|o| o.blocks != self.last_block) {
            self.last_block = o.blocks;
            self.sidecar.emit("output", r.at_us, &o);
        }
        r
    }

    fn finish(&mut self, summary: Option<&Summary>) {
        let r = self.sample(true);
        let status = match summary {
            None => "failed",
            Some(s) if s.discarded => "discarded",
            Some(s) if s.cancelled => "cancelled",
            Some(_) => "success",
        };
        let output = *self.output.lock().unwrap_or_else(|p| p.into_inner());
        let mut line = format!(
            "{status} | {} packer reports over {} keys",
            r.reports,
            r.keys.len()
        );
        if let Some((key, k)) = r.keys.iter().max_by_key(|(_, k)| k.max_us) {
            line.push_str(&format!(
                " | longest packer report {:.3} ms on key {key}",
                k.max_us as f64 / 1000.0
            ));
        }
        if r.detail_lost > 0 {
            line.push_str(&format!(
                " | {} pass records lost from JSONL",
                r.detail_lost
            ));
        }
        if let Some(s) = summary {
            line.push_str(&format!(
                " | {:.3}s wall, {:.3}s audio, {} bytes from output writer",
                s.wall_secs, s.audio_secs, s.bytes
            ));
        }
        if let Some(o) = output {
            if let Some(peak) = o.peak_before_clamp {
                line.push_str(&format!(" | output peak before clamp {peak:.6}"));
            }
            if let Some(n) = o.clipped_samples {
                line.push_str(&format!(" | {n} samples clipped"));
            }
        }
        if self.sidecar.file.is_some() {
            self.sidecar.emit("end",r.at_us,&serde_json::json!({
                "status":status,"wall_secs":summary.map(|s|s.wall_secs),"audio_secs":summary.map(|s|s.audio_secs),
                "bytes":summary.map(|s|s.bytes),"reports":r.reports,"keys":r.keys,"detail_lost":r.detail_lost,
                "output":output
            }));
        }
        renderlog::note(if summary.is_some() { "DONE" } else { "MERLIN" }, &line);
    }
}

pub(super) struct Sampler {
    writer: Arc<Mutex<Writer>>,
    output: Arc<Mutex<Option<Output>>>,
    worker: Option<(mpsc::Sender<()>, JoinHandle<()>)>,
}

impl Sampler {
    pub(super) fn start(progress: &Arc<MerlinProgress>, path: &Path, profile: bool) -> Self {
        let telemetry = progress.attach_telemetry(profile);
        renderlog::watch_merlin(progress);
        let offset = renderlog::elapsed_us().saturating_sub(telemetry.now_us());
        let output = Arc::new(Mutex::new(None));
        let writer = Arc::new(Mutex::new(Writer {
            progress: progress.clone(),
            telemetry,
            output: output.clone(),
            sidecar: Sidecar::open(path, profile, offset),
            vram: None,
            profile,
            milestones: [false; 4],
            last_block: 0,
        }));
        let task = writer.clone();
        let (tx, rx) = mpsc::channel();
        let worker = match std::thread::Builder::new()
            .name("falconeye-merlin".into())
            .spawn(move || {
                while let Err(mpsc::RecvTimeoutError::Timeout) =
                    rx.recv_timeout(Duration::from_secs(1))
                {
                    task.lock().unwrap_or_else(|p| p.into_inner()).sample(false);
                }
            }) {
            Ok(handle) => Some((tx, handle)),
            Err(_) => {
                renderlog::note(
                    "WARN",
                    "Merlin periodic sampling unavailable, collecting final counters only",
                );
                None
            }
        };
        Self {
            writer,
            output,
            worker,
        }
    }

    pub(super) fn block(&self, t: &Tick) {
        let peak = t.driver.output_peak();
        *self.output.lock().unwrap_or_else(|p| p.into_inner()) = Some(Output {
            blocks: t.driver.stats.blocks,
            audio_secs: t.driver.seconds_rendered(),
            peak_before_clamp: peak.is_finite().then_some(peak),
            clipped_samples: t.cfg.clamp_output.then_some(t.driver.stats.clipped),
        });
    }

    fn stop(&mut self) {
        if let Some((tx, handle)) = self.worker.take() {
            drop(tx);
            if handle.join().is_err() {
                renderlog::note("WARN", "Merlin periodic sampler stopped unexpectedly");
            }
        }
    }

    pub(super) fn finish(mut self, summary: Option<&Summary>) {
        self.stop();
        self.writer
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .finish(summary);
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.stop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::merlin::telemetry::Prepass;
    use serde_json::Value;

    fn scratch() -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "merlin_log_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&d).unwrap();
        d
    }

    #[test]
    fn clock_and_device_busy_do_not_keep_a_stalled_key_alive() {
        let p = MerlinProgress::new();
        p.begin_arming(100);
        let t = p.attach_telemetry(false);
        let a = p.watch_marker();
        p.add_pre(50, 10);
        assert_ne!(a, p.watch_marker());
        p.begin_rendering(&[10], 3, None);
        let b = p.watch_marker();
        p.add_device(70, 30);
        assert_eq!(b, p.watch_marker());
        crate::merlin::keyparse::Watch::extracted(&*p);
        let c = p.watch_marker();
        assert_ne!(b, c);
        assert_eq!(p.snapshot().pre_notes, 10);
        t.pass(0, Duration::ZERO);
        let d = p.watch_marker();
        assert_ne!(c, d);
        p.at(0, 1);
        assert_ne!(d, p.watch_marker());
    }

    #[test]
    fn terminal_drain_is_complete_even_before_the_first_tick() {
        let d = scratch();
        for (status, summary) in [
            ("failed", None),
            (
                "cancelled",
                Some(Summary {
                    cancelled: true,
                    ..Default::default()
                }),
            ),
            (
                "discarded",
                Some(Summary {
                    cancelled: true,
                    discarded: true,
                    ..Default::default()
                }),
            ),
        ] {
            let path = d.join(format!("{status}.log"));
            let p = MerlinProgress::new();
            let s = Sampler::start(&p, &path, true);
            p.begin_arming(1024);
            if status != "cancelled" {
                let t = p.telemetry().unwrap();
                t.prepass(Prepass {
                    events: 5_488_179_437,
                    note_ons: 2_743_315_329,
                    scan_us: 1,
                    store_bytes_events: None,
                });
                p.begin_rendering(&[1], 2, None);
                t.pass(0, Duration::from_micros(100));
                t.pass(0, Duration::from_micros(50));
            }
            s.finish(summary.as_ref());
            let data = std::fs::read_to_string(sidecar_path(&path)).unwrap();
            let events: Vec<Value> = data
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
            let count = |name: &str| events.iter().filter(|e| e["kind"] == name).count();
            assert_eq!(
                (count("end"), count("arming"), count("rendered")),
                (1, 1, 0)
            );
            let last = events.last().unwrap();
            assert_eq!(last["kind"], "end");
            assert_eq!(last["data"]["status"], status);
            assert!(last["data"]["output"].is_null());
            if status != "cancelled" {
                assert_eq!(count("pass"), 2);
                assert_eq!(last["data"]["keys"][0][1]["max_us"], 100);
            }
            prune_companion(&path);
            assert!(!sidecar_path(&path).exists());
        }
        std::fs::remove_dir(d).unwrap();
    }

    #[test]
    fn disabled_or_unavailable_sidecar_is_harmless() {
        let dir = scratch();
        let log = dir.join("name.log");
        let side = sidecar_path(&log);
        assert!(Sidecar::open(&log, false, 0).file.is_none());
        assert!(!side.exists());
        std::fs::write(&side, b"existing user data").unwrap();
        assert!(Sidecar::open(&log, true, 0).file.is_none());
        prune_companion(&log);
        assert_eq!(std::fs::read(&side).unwrap(), b"existing user data");
        std::fs::remove_file(side).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
