// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The interface the driver renders through. \[1\]

use crate::voice::SpawnCmd;
use anyhow::Result;

#[derive(Debug, Clone, Copy, Default)]
pub struct BlockStats {
    pub active_voices: u64,
    /// The voices those stand for: `active_voices` with each counted once for \[2\]
    pub effective_voices: u64,
    /// Voices killed to make room, cumulative.
    pub stolen: u64,
    /// Note-ons that never became voices, cumulative.
    pub dropped: u64,
    /// Peak absolute sample in the last block, before limiting.
    pub peak: f32,
}

pub trait Backend {
    /// Publish this block's note-offs: `meta` is the interleaved per-slot \[3\]
    fn set_gates(&mut self, meta: &[u32], runs: &[u32]) -> Result<()>;

    /// Publish this block's per-channel controller state. `rows` is \[4\]
    fn set_channels(&mut self, rows: &[u32], bend: bool, gain: bool, variant: bool, cut: bool)
        -> Result<()>;

    /// Install one copy of the region params table. Variant 0 is the \[5\]
    fn set_params_variant(
        &mut self,
        index: u32,
        data: std::sync::Arc<Vec<crate::bank::RegionParams>>,
        menv: std::sync::Arc<Vec<crate::bank::ModEnvParams>>,
    ) -> Result<()>;

    /// Whether a voice may be gliding at any point of the next block, so that \[6\]
    fn set_glide(&mut self, _active: bool) -> Result<()> {
        Ok(())
    }

    /// Add voices to the pool. May steal or drop according to the configured \[7\]
    fn spawn(&mut self, cmds: &[SpawnCmd]) -> Result<()>;

    /// Whether this backend can take a block's commands in parts: \[8\]
    fn spawn_parts(&self) -> bool {
        false
    }

    /// One part of a block's commands, in the order `spawn` would have had \[9\]
    fn spawn_part(&mut self, cmds: &[SpawnCmd]) -> Result<()> {
        self.spawn(cmds)
    }

    /// The block's last part has been handed over.
    fn spawn_end(&mut self) -> Result<()> {
        Ok(())
    }

    /// Start rendering one block. Returns once the work is queued; the audio \[10\]
    fn submit(&mut self) -> Result<()>;

    /// Wait for the block started by `submit` and write it into `out`, \[11\]
    fn finish(&mut self, out: &mut [f32]) -> Result<()>;

    /// Step over one block without rendering it, in place of `set_gates` \[12\]
    fn skip_block(&mut self) -> Result<()>;

    /// Write what the backend carries from one block to the next -- the live \[13\]
    fn save_state(&mut self, _w: &mut dyn std::io::Write) -> Result<()> {
        anyhow::bail!("the {} backend cannot save a render's state", self.name())
    }

    /// The other half: take back what `save_state` wrote, from a backend that \[14\]
    fn load_state(&mut self, _r: &mut dyn std::io::Read) -> Result<()> {
        anyhow::bail!("the {} backend cannot load a render's state", self.name())
    }

    /// Render one block, start to finish. \[15\]
    fn render(&mut self, out: &mut [f32]) -> Result<()> {
        self.submit()?;
        self.finish(out)
    }

    fn stats(&self) -> BlockStats;

    fn name(&self) -> &'static str;

    /// Whether this backend has a fixed voice pool that admission must respect. \[16\]
    fn has_pool(&self) -> bool {
        true
    }

    /// Frames of leading output the driver must run and throw away. \[17\]
    fn output_latency_frames(&self) -> u64 {
        0
    }

    /// A backend that rendered the whole song before the driver began, and \[18\]
    fn prerendered_blocks(&self) -> Option<(u64, u64)> {
        None
    }

    /// For such a backend, what the driver that did read the events counted, \[19\]
    fn event_counts(&self) -> Option<crate::driver::DriverStats> {
        None
    }

    /// Per-pass timings from the last block, for `--profile`. Empty when the \[20\]
    fn timings(&self) -> Vec<(&'static str, f64)> {
        Vec::new()
    }

    /// Lose the device on purpose, for testing what a render does when the \[21\]
    #[cfg(feature = "dev")]
    fn lose_device(&mut self) {}
}
