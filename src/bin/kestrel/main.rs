// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Kestrel's executable. Started with no arguments -- which is what
//! double-clicking it does -- it opens the guided renderer in `tui`. The whole
//! command line is still here, behind `--force-cli`, and both front ends drive
//! the one render pipeline in `render`. Neither is a windowed GUI: the guided
//! renderer is a terminal UI that borrows the platform's file pickers.

mod api;
mod feed;
mod render;
mod settings;
mod tui;
mod update;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use kestrel::limiter::LimiterMode;
use kestrel::config::{
    AdmitRule, BackendKind, Config, EnvelopeCurve, Interpolation, StealRule,
};
use kestrel::{gpu, load_bank};
#[cfg(feature = "dev")]
use kestrel::{testkit, wav};
use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Instant;

/// The version `--version` prints, marked when this is a dev build so a bug
/// report says which option set it came from. See the `dev` feature.
#[cfg(feature = "dev")]
const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (dev)");
#[cfg(not(feature = "dev"))]
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// What the command line logs unless `RUST_LOG` says otherwise: Kestrel's own
/// information, and only warnings from the GPU stack. wgpu's DX12 backend logs
/// every shader it generates at info, which opened every DX12 render with
/// pages of HLSL.
pub(crate) const LOG_FILTER: &str = "info,wgpu_core=warn,wgpu_hal=warn,naga=warn";

/// Which option set this build has: `dev` with the developer options and
/// commands, `release` without them, as the downloadable zips are built.
pub(crate) const BUILD: &str = if cfg!(feature = "dev") { "dev" } else { "release" };

#[derive(Parser)]
#[command(name = "kestrel", version = VERSION, about = "GPU-accelerated SoundFont/SFZ renderer for black MIDI")]
struct Cli {
    /// Run from the command line. Given any other arguments without this,
    /// Kestrel points at the guided renderer instead of running them; with no
    /// arguments at all it opens the guided renderer.
    // Routed on before clap runs, in `route`. Declared so clap accepts it in
    // any position and lists it in help, not so anything reads it here.
    #[allow(dead_code)]
    #[arg(long = "force-cli", global = true)]
    force_cli: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)] // RenderArgs is big and there is one of it
enum Cmd {
    /// Render a MIDI file to WAV.
    Render(RenderArgs),
    /// Render several MIDIs, each with the soundfonts a JSON file gives it.
    ///
    /// The file names the jobs, and flags they share as they would be typed
    /// after `render`. Jobs run one after another, grouped by soundfont set so
    /// each set loads once, and each file is the same bytes a render of that
    /// MIDI on its own would write. A job that fails does not stop the rest.
    /// The format is described in BATCH.md.
    Batch {
        /// The batch file, `.json`.
        file: PathBuf,
    },
    /// Continue a render from the checkpoint it saved.
    ///
    /// A render saves its progress as it goes (see --checkpoint-every), and
    /// when it is stopped. This runs the same command again from there. A
    /// render of one file carries on from the block it had come to, so the
    /// minutes already rendered are not rendered again; a render with --tracks
    /// does not render the tracks it had finished again. The file it writes is
    /// the same bytes an uninterrupted render would have written (an Opus file
    /// has a random serial number in its header that ffmpeg draws each time,
    /// so there it is the same audio). It is refused, and says why, if
    /// anything the render depended on has changed: this build of Kestrel, the
    /// MIDI, a soundfont, the graphics card or backend.
    Resume {
        /// The checkpoint, `.krsm`: beside the output, or `stems.krsm` in the
        /// stems' folder.
        file: PathBuf,
    },
    /// Print what the loader made of a soundfont or MIDI file.
    Info {
        /// A soundfont (.sf2, .sfz) or a MIDI file (.mid, .midi).
        path: PathBuf,
        /// Frames per render block, for the per-block density report. Match
        /// what you intend to render with.
        #[arg(long, default_value_t = 4096)]
        block: u32,
        #[arg(long, default_value_t = 48000)]
        rate: u32,
        /// Voices each note-on spawns, for the memory projection. 2 is right
        /// for any stereo library, because a stereo sample becomes two
        /// hard-panned mono regions; a compact mono bank is 1, and a layered
        /// one is higher. The figures scale with it.
        ///
        /// Named apart from `render --layers`, which is a different quantity:
        /// that one caps voices per note-on, this one describes how many the
        /// soundfont actually spawns.
        #[arg(long = "sf-layers", default_value_t = 2)]
        sf_layers: u32,
        /// The soundfont's release time, in seconds. Sets the window the voice
        /// estimate counts over; a voice outlives its note-off by roughly this
        /// long, and in black MIDI that is nearly its whole life.
        #[arg(long = "sf-release", default_value_t = 1.0)]
        sf_release: f64,
        /// Read `--sf-layers` and `--sf-release` off this soundfont instead of
        /// taking them on trust. Both describe the soundfont, so neither is
        /// something the caller should have to know: layers is how many
        /// regions a note-on actually matches, and release is `ampeg_release`,
        /// which the loader has already parsed.
        #[arg(short = 's', long = "soundfont")]
        soundfont: Option<PathBuf>,
    },
    /// Cut a MIDI into N note-slice streams, for material too dense to render
    /// whole.
    ///
    /// Merlin's host memory scales with notes *sounding at once*, and a file
    /// whose peak is instantaneous cannot be split by time -- rendering that
    /// one second alone costs what rendering the file costs. Splitting the
    /// note set does bound it, and because merlin's mixdown is linear and it
    /// drops nothing, the slices sum back to the whole render exactly.
    ///
    /// This is the parse half, and it exists because deciding slice membership
    /// in the event loop would cost a full MIDI parse per slice: 600 s a pass
    /// on a 15.8 GB file, or 2.7 hours across sixteen, against a render that
    /// is minutes. Reading once and writing N compact streams is one
    /// sequential pass over the file.
    ///
    /// Render each stream with `render --note-slice`, then sum the stems with
    /// `cargo run --release --example merge_stems`.
    Slice {
        /// Input MIDI file.
        midi: PathBuf,
        /// How many slices to cut it into. Memory scales down by roughly this
        /// factor and parse time does not scale up, so the only cost is disk
        /// and the per-pass fixed overhead.
        #[arg(short = 'n', long = "slices")]
        slices: u16,
        /// Directory for the streams and the manifest. Created if absent.
        #[arg(short = 'o', long = "out")]
        out: PathBuf,
    },
    /// List a MIDI's tracks: how many notes each holds and at which
    /// velocities, its channels, when its notes start and stop, and which
    /// tracks carry only controllers. Every track is read on its own and in
    /// parallel, so on a file with many tracks this is far quicker than `info`.
    Tracks {
        /// A MIDI file (.mid, .midi).
        midi: PathBuf,
        /// Threads to read tracks on; 0 is one per core.
        #[arg(long, default_value_t = 0)]
        jobs: usize,
        /// Sample rate the times are worked out at.
        #[arg(long, default_value_t = 48000)]
        rate: u32,
        /// Also count the notes `render --min-velocity` would keep, per track.
        #[arg(long = "min-velocity", value_name = "VEL")]
        min_velocity: Option<u8>,
    },
    /// Compare two WAV files and report the null-test difference.
    #[cfg(feature = "dev")]
    Null {
        /// The reference render.
        a: PathBuf,
        /// The render to compare against it.
        b: PathBuf,
        /// Fail if the peak difference is above this many dB.
        #[arg(long, default_value_t = -80.0)]
        threshold: f64,
    },
    /// List the GPU adapters wgpu can see. Each backend is listed in a process
    /// of its own, so a graphics driver that crashes while listing costs only
    /// its backend, which is then named with how its listing ended.
    GpuInfo {
        /// Only this backend: vulkan, dx12 or metal.
        #[arg(long = "gpu-backend", value_name = "NAME")]
        gpu_backend: Option<String>,
    },
    /// Report which ffmpeg encoded output would use, where it was found, and
    /// which containers this build can write. Exits non-zero if ffmpeg is
    /// missing or an encoder a preset needs is absent, so it works as a setup
    /// check and not only as something to read.
    FfmpegInfo {
        /// Use this ffmpeg instead of searching. Overrides the FFMPEG
        /// environment variable.
        #[arg(long = "ffmpeg", value_name = "PATH")]
        ffmpeg: Option<PathBuf>,
    },
    /// Let another program drive Kestrel: requests as JSON lines on stdin,
    /// responses, log lines and live render telemetry as JSON lines on
    /// stdout. For GUIs; the protocol is in API.md.
    ///
    /// A session loads MIDIs and soundfonts, lists adapters, ffmpeg and every
    /// render option with its default, runs renders with progress, pull-mode
    /// snapshots and cancel, and keeps a soundfont loaded between renders. It
    /// ends when stdin closes.
    Api,
    /// Ask GitHub whether a newer Kestrel has been released. Reads the latest
    /// release's version and nothing else: nothing is downloaded or installed.
    /// The guided renderer does the same check when it starts, unless the
    /// KESTREL_NO_UPDATE_CHECK environment variable is set.
    CheckUpdate,
    /// Write a machine report to send with a bug report: this machine's
    /// hardware, drivers and graphics settings, Windows' records of driver
    /// resets and crashes, recent render logs, and a GPU self-test. The PC's
    /// and the account's names are left out. Also under Extras.
    Report {
        /// Skip the GPU self-test, which loads each GPU for up to a minute.
        #[arg(long = "no-self-test")]
        no_self_test: bool,
        /// Write the report into this folder instead of `reports` beside kestrel.
        #[arg(long, value_name = "DIR")]
        out: Option<PathBuf>,
        /// Also list Windows' own GPU crash dumps and read its reports of GPU
        /// resets. Windows asks for administrator permission; Kestrel only
        /// reads, and copies no dump.
        #[arg(long)]
        system: bool,
        /// Only this backend's adapters, and the self-test only on them: vulkan,
        /// dx12 or metal.
        #[arg(long = "gpu-backend", value_name = "NAME")]
        gpu_backend: Option<String>,
    },
    /// The machine report's administrator step, run elevated by `report
    /// --system`; never by hand. See `kestrel::falconeye::system`.
    #[command(hide = true)]
    FalconeyeSystem {
        #[arg(long)]
        out: PathBuf,
    },
    /// One GPU's self-test, in a process of its own, for the machine report to
    /// read; never by hand. See `kestrel::falconeye::selftest`.
    #[command(hide = true)]
    FalconeyeSelftest {
        #[arg(long)]
        adapter: String,
        #[arg(long)]
        backend: String,
        #[arg(long)]
        max_voices: u32,
        /// The test's soundfont, which the report has written.
        #[arg(long)]
        sf: PathBuf,
    },
    /// Watch a render from outside and report how it ended, if it did not end
    /// cleanly. Started by a render with its log, never by hand; see
    /// `kestrel::falconeye::watch`.
    #[command(hide = true)]
    Falconeye {
        /// The render's process.
        #[arg(long)]
        pid: u32,
        /// The render's log.
        #[arg(long)]
        log: PathBuf,
        /// What the log is the log of: a render, or the guided renderer's
        /// environment check.
        #[arg(long, default_value = kestrel::falconeye::renderlog::RENDER)]
        subject: String,
    },
    /// One backend's GPU adapters, as JSON lines, for a listing in another
    /// process to read; never by hand. See `kestrel::gpu::listing`.
    #[command(hide = true)]
    ListAdapters {
        #[arg(long)]
        backend: String,
    },
    /// Download an ffmpeg into an `ffmpeg/` directory beside this executable.
    ///
    /// Deliberately a separate command and never part of a render: a flag on
    /// `render` would end up in scripts and fetch unattended. Nothing is
    /// installed system-wide and PATH is not modified, so undoing this is
    /// deleting that directory.
    GetFfmpeg {
        /// Print what would be downloaded, and where, then exit.
        #[arg(long = "dry-run")]
        dry_run: bool,
        /// Skip the confirmation prompt.
        #[arg(short = 'y', long = "yes")]
        yes: bool,
        /// The SHA-256 the archive must have, from the vendor's published
        /// checksum. Required, because no digest is pinned in this build; the
        /// first run prints the one it saw so it can be checked and passed back.
        #[arg(long = "accept-hash", value_name = "SHA256")]
        accept_hash: Option<String>,
        /// Install somewhere other than beside the executable.
        #[arg(long = "dir", value_name = "PATH")]
        dir: Option<PathBuf>,
    },
    /// Write synthetic soundfonts and MIDI files, for benchmarking against
    /// material you can reproduce exactly.
    ///
    /// A development command: hidden from help and from the guided renderer,
    /// and only in a dev build, for the tests and the benchmarks.
    #[cfg(feature = "dev")]
    #[command(hide = true)]
    GenAssets {
        dir: PathBuf,
        /// Also write a soundfont with a sample pool of this many MiB, for
        /// benchmarking against a pool that does not fit in cache.
        #[arg(long = "big-mb")]
        big_mb: Option<usize>,
        /// Also write a MIDI with this many sustained notes, for benchmarking
        /// a pool that stays full.
        #[arg(long = "sustained")]
        sustained: Option<usize>,
    },
}

#[derive(Args)]
#[command(group(clap::ArgGroup::new("per_track").args(["track", "tracks"])))]
struct RenderArgs {
    /// Input MIDI file. Give several to render a batch: each becomes a file of
    /// its own in the folder -o names, all with the same soundfonts, one after
    /// another. For different soundfonts per MIDI, see `kestrel batch`.
    #[arg(required_unless_present = "note_slice")]
    midi: Option<PathBuf>,
    /// More MIDI files, for a batch. See `midi`.
    #[arg(value_name = "MORE_MIDI")]
    more_midi: Vec<PathBuf>,
    /// Render one note-slice stream written by `kestrel slice` instead of a
    /// MIDI file, and write it as a stem to be summed later.
    ///
    /// Opt-in, and off every ordinary render's path: a file that fits is
    /// rendered whole, and nothing here changes what that does. This is for
    /// material whose notes-sounding-at-once will not fit in RAM, where the
    /// only way through is to render a partition of the note set a part at a
    /// time and add the parts up.
    ///
    /// Use `--limiter off --format float32` with it. The limiter is not a
    /// linear operator, so it has to run once on the sum -- limiting each
    /// slice and adding them neither bounds the total nor sounds like the mix.
    /// `examples/merge_stems.rs` does the sum and runs the same limiter a
    /// whole render would have.
    ///
    /// Exact on `--backend merlin`, which has no pool and drops nothing.
    /// The per-voice backends admit and steal by what is present, so a slice
    /// of one is not a part of the whole; the renderer warns.
    #[arg(long = "note-slice", value_name = "FILE", conflicts_with = "midi")]
    note_slice: Option<PathBuf>,
    /// Soundfont, .sf2 or .sfz. Repeat to layer: each one is merged on top of
    /// the ones before it, and its presets replace anything already at the same
    /// bank and program. A General MIDI .sf2 followed by a piano .sfz gives GM
    /// with that piano on program 0, which is the usual arrangement.
    #[arg(short = 's', long = "soundfont", required = true, num_args = 1..)]
    soundfont: Vec<PathBuf>,
    /// Programs of bank 0 the *last* `-s` should take over, comma separated,
    /// e.g. `0,1` for both grand pianos. Ranges with `-`, so `0-7` is the whole
    /// GM piano family. Without this it takes only the program it declares,
    /// which for an .sfz is program 0.
    #[arg(long = "sf-programs", value_name = "LIST")]
    sf_programs: Option<String>,
    /// Output file. The extension picks the container: .wav is written
    /// directly, and .opus/.mp3/.ogg/.flac/.m4a are encoded through ffmpeg at a
    /// high-quality preset chosen per container. Encoding needs ffmpeg on PATH;
    /// see `kestrel ffmpeg-info`.
    ///
    /// With several MIDIs this is a folder, created if it is not there, and
    /// each file in it is named after its MIDI.
    #[arg(short = 'o', long = "out")]
    out: PathBuf,
    /// With several MIDIs: the format of the files in the -o folder, as an
    /// extension. `wav` when not given.
    #[arg(
        long = "out-format",
        value_name = "EXT",
        value_parser = ["wav", "flac", "opus", "ogg", "mp3", "m4a"]
    )]
    out_format: Option<String>,
    /// ffmpeg to use for encoded output. Only needed when it is not on PATH or
    /// a specific build is wanted; overrides the FFMPEG environment variable.
    #[arg(long = "ffmpeg", value_name = "PATH")]
    ffmpeg: Option<PathBuf>,

    /// Which renderer: the GPU, the single-threaded CPU reference the GPU is
    /// checked against, or merlin, the experimental convolution backend. The
    /// CPU path exists for null tests and is far too slow for real material.
    #[arg(long, default_value = "gpu", value_parser = ["cpu", "gpu", "merlin"])]
    backend: String,
    /// Output sample rate in Hz. Every sample in the soundfont is converted to
    /// it when the soundfont loads.
    #[arg(long, default_value_t = 48000)]
    rate: u32,
    /// Frames per render block. Admission and stealing are decided once a
    /// block, so this is also their granularity.
    #[arg(long, default_value_t = 4096)]
    block: u32,
    /// Most voices sounding at once. `gpu-info` prints the largest each
    /// adapter takes.
    #[arg(long = "max-voices", default_value_t = 1 << 20)]
    max_voices: u32,
    /// Sample interpolation: nearest, linear or cubic. Cubic reads twice as
    /// many samples a voice.
    #[arg(long, default_value = "linear")]
    interp: String,
    /// Sample phase policy. Analytic prepares a quadrature cache during loading.
    #[arg(long = "phase-mode", default_value = "baseline", value_parser = ["baseline", "analytic"])]
    phase_mode: String,
    /// Analytic rotation strength, from 0 (unchanged) to 1 (full range).
    #[arg(long = "phase-strength", default_value_t = 1.0)]
    phase_strength: f32,
    /// Deterministic analytic angle seed.
    #[arg(long = "phase-seed", default_value_t = 0)]
    phase_seed: u64,
    /// Number of cached analytic angles, 1..64. Ignored with --phase-continuous.
    #[arg(long = "phase-pool", default_value_t = 64)]
    phase_pool: u32,
    /// Assign continuous angles per MIDI tick/channel/key instead of a finite pool.
    #[arg(long = "phase-continuous")]
    phase_continuous: bool,
    /// Leave this source-sample prefix unchanged, then blend over 10 ms.
    #[arg(long = "phase-preserve-attack-ms", default_value_t = 0.0)]
    phase_preserve_attack_ms: f32,
    /// Maximum analytic quadrature cache in MiB; fails before allocating more.
    #[arg(long = "phase-cache-mib", default_value_t = 2048)]
    phase_cache_mib: u64,
    /// Maximum temporary analytic FFT workspace in MiB.
    #[arg(long = "phase-scratch-mib", default_value_t = 512)]
    phase_scratch_mib: u64,
    /// Ceiling on how much of the voice pool one block may steal, in percent.
    /// 100 lets a saturated block replace the entire pool, which pumps.
    #[arg(long = "steal-percent", default_value_t = 25)]
    steal_percent: u32,
    /// Skip every note-on quieter than this velocity, as if the file did not
    /// contain it: 10 skips velocities 1-9. Skipped notes are dropped on the
    /// host with their note-offs, before anything is built for them, so they
    /// cost next to nothing. 0 keeps every note.
    #[arg(
        long = "min-velocity",
        default_value_t = 0,
        value_parser = clap::value_parser!(u8).range(0..=127)
    )]
    min_velocity: u8,
    /// Hold every note to BASSMIDI's 4 ms envelope grid: a note-off takes
    /// effect at the next 4 ms step counted from its note-on, and a release
    /// shorter than that fades over one step. For MIDIs that rely on BASSMIDI
    /// sounding notes shorter than 4 ms, such as audio encoded as one-sample
    /// notes, which render silent without it. Costs about 12% of the render.
    #[arg(long = "note-grid")]
    note_grid: bool,
    /// Ignore the soundfont's own low-pass filter: its cutoff, resonance,
    /// velocity tracking and filter envelope.
    #[arg(long = "no-filter")]
    no_filter: bool,
    /// How tempo changes are timed: bassmidi (the default) as BASSMIDI's own
    /// MIDI player does, where a change takes effect on the next whole sample
    /// and the ticks it ran past carry over; or exact, the tempo map as written,
    /// as OmniConverter plays it. They differ only on files with many tempo
    /// changes, such as tempo tricks: by a few milliseconds, or by seconds over
    /// a song when the tempo jumps by thousands of times. Exact is also the
    /// same length at every --rate.
    #[arg(long = "tempo-timing", value_name = "bassmidi|exact", default_value = "bassmidi",
        value_parser = ["bassmidi", "exact"])]
    tempo_timing: String,
    /// Simulate realtime playback: every event arrives when a player that looks
    /// at the MIDI once a video frame would have sent it, at the end of the frame
    /// it falls in. Two renders are the same bytes. Turns --note-grid on, and
    /// a note that starts and ends within one frame is let go at once, as
    /// BASSMIDI plays one. Any other --rts- flag turns it on too. Not for merlin.
    #[arg(long = "rts")]
    rts: bool,
    /// Realtime simulation: the player's frame rate, 1 to 1000; 60 when not given.
    #[arg(long = "rts-hz", value_name = "HZ")]
    rts_hz: Option<f64>,
    /// Realtime simulation: the total a frame's length may vary by, as a
    /// percentage of it, 0 to 200; 50 when not given, which is from 25% short to
    /// 25% long. 0 is a perfectly steady player.
    #[arg(long = "rts-tol", value_name = "PERCENT")]
    rts_tol: Option<f64>,
    /// Realtime simulation: hitches a minute, on average, 0 to 120. The player
    /// stalls for 50 to 250 ms and what it held up arrives in one burst. None
    /// when not given.
    #[arg(long = "rts-hitch", value_name = "PER_MINUTE")]
    rts_hitch: Option<f64>,
    /// Realtime simulation: another number is another performance, with other
    /// frame lengths; the same number is the same bytes. 0 when not given.
    #[arg(long = "rts-seed", value_name = "N")]
    rts_seed: Option<u64>,
    /// Play the file as the 31-EDO template writes it: note keys 0 to 255,
    /// one step of the 31-step octave each, sounded on three channels that the
    /// file's own tuning messages set a few tens of cents apart. A file with a
    /// note key over 127 and a scale/octave tuning message is played this way
    /// without this flag (`kestrel info` says whether a file is one). The flag is
    /// for a template file whose keys or tuning messages come later in each track
    /// than the start that is looked at, or that has no tuning messages.
    #[arg(long = "31edo")]
    edo31: bool,
    /// Render only this track, numbered from 1 as `kestrel tracks` lists them:
    /// its own notes and controllers, timed by the whole file's tempo whichever
    /// track carries it, with every MIDI port folded onto the first. The file
    /// is scanned before the render starts. --phase-* does not apply.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    track: Option<u32>,
    /// Render these tracks as stems, each alone as --track renders one and
    /// each to a file of its own, in a folder named after the MIDI inside the
    /// directory -o names -- or, with --merge, summed into the one file -o
    /// names. `all` is every track with notes; otherwise track numbers and
    /// ranges, `1-40,57,90-`, a range with no end running to the last track.
    /// --max-voices is a total, split evenly between the tracks, and a track
    /// --min-velocity would empty is skipped.
    #[arg(long, value_name = "LIST", conflicts_with = "track")]
    tracks: Option<String>,
    /// With --track or --tracks: whether the file's setup tracks --
    /// controllers, programs and bends, no notes -- reach each track as they
    /// would in a render of the whole file (apply), or are left out (ignore).
    /// With channel, each track also hears what every other track sends to the
    /// channels it plays on: another track's fade, duck or CC120 reaches it.
    #[arg(
        long = "setup-tracks",
        default_value = "apply",
        value_parser = ["apply", "ignore", "channel"],
        requires = "per_track"
    )]
    setup_tracks: String,
    /// With --tracks: the format every stem is written in. 32-bit float WAV
    /// stems are written without the limiter, so they add back up to the mix;
    /// every other format limits each stem.
    #[arg(
        long = "stem-format",
        default_value = "wav",
        value_parser = ["wav", "flac", "opus", "ogg", "mp3", "m4a"],
        requires = "tracks",
        conflicts_with = "track"
    )]
    stem_format: String,
    /// With --tracks: one file instead of a folder of stems. Every track is
    /// still rendered alone; they are summed exactly, and --volume and the
    /// limiter apply to the sum, once, as in a normal render. -o is that file.
    #[arg(long, requires = "tracks", conflicts_with_all = ["stem_format", "track"])]
    merge: bool,
    /// Save the progress every this many minutes (fractions are fine), 0 for
    /// never, so a render that crashes or loses power can be continued with
    /// `kestrel resume`. The progress is also saved if the render is stopped.
    /// A render of one file saves the state of the render itself -- about
    /// 100 MiB at a million voices, beside the output as `<file>.krsm` -- and
    /// holds for the second or two that takes; with --tracks, a merge saves
    /// its running mix and stems list each stem as it is finished. While it
    /// runs, the audio is in `<name>.partial.<ext>`, which becomes the
    /// output when the render is whole; an encoded format also keeps the
    /// samples it is fed, in `<file>.krsm.pcm`.
    #[arg(long = "checkpoint-every", value_name = "MIN", default_value_t = kestrel::resume::DEFAULT_EVERY_MINUTES as f64)]
    checkpoint_every: f64,
    /// Keep no resume file: save no progress as the render goes, none when it
    /// is stopped, and keep nothing beside the output (no `.krsm`, no
    /// `.partial`, no kept samples). The audio is written straight to the
    /// output file, so a render that is stopped or crashes leaves what it had
    /// written there, and cannot be continued. For a render that is not worth
    /// continuing: a test, or one that is about to be run again. (To stop a
    /// render that is running without keeping its progress, in the guided
    /// renderer press Ctrl+C and then Ctrl+D; the API's `cancel` takes
    /// `"discard": true`.)
    #[arg(long = "no-resume", conflicts_with = "checkpoint_every")]
    no_resume: bool,
    /// With --tracks: how many threads do the host's share of the tracks.
    /// Held to this machine's cores less two.
    #[arg(long = "track-jobs", value_name = "N", default_value_t = kestrel::tracks::default_jobs(), requires = "tracks", conflicts_with = "track")]
    track_jobs: usize,
    /// WAV sample format. Encoded containers take float and refuse anything
    /// else.
    #[arg(long, default_value = "float32", value_parser = ["float32", "pcm16"])]
    format: String,
    /// Volume of the finished file as a percentage, from 0 to 200: 100 leaves
    /// it as it is, 50 is half (6 dB down, dense passages included), 0 is
    /// silent. Up to 100 it applies after the limiter. Above 100 the extra goes
    /// in ahead of the limiter, which still holds the file at the ceiling, so
    /// it makes the mix denser rather than louder.
    #[arg(
        long,
        value_name = "PERCENT",
        default_value_t = 100.0,
        value_parser = parse_volume,
        allow_negative_numbers = true
    )]
    volume: f32,
    /// Render duplicate notes -- the same channel, key, velocity, tick and
    /// release, as layered tracks write them -- as one voice at their summed
    /// gain: on (the default) or off. The same sound to within float rounding;
    /// on a dense file far more of it is heard, because fewer voices are stolen
    /// or dropped.
    #[arg(long = "coalesce", value_name = "on|off", default_value = "on", num_args = 0..=1,
        default_missing_value = "on", value_parser = parse_on_off)]
    coalesce: bool,
    /// Which limiter: balanced (the default: the mix goes in 2.5 dB lower, sustained
    /// loud passages are levelled before the brickwall so the peaks are not
    /// pinned at the ceiling, about omni's level and 3 dB under the brickwall's,
    /// and a loud burst is let go of in about 150 ms where omni takes half a
    /// second), brickwall (lookahead true-peak, the default until balanced), off, or
    /// omni (the OmniConverter port, deprecated for rendering).
    #[arg(long, default_value = "balanced", value_parser = ["balanced", "brickwall", "omni", "off"])]
    limiter: String,
    /// Brickwall ceiling in dBFS. Defaults to 0 (flat full scale) for .wav and
    /// .flac, and to -1 for the lossy containers, which need headroom because
    /// their decoders overshoot what was encoded. An explicit value always wins.
    #[arg(long = "ceiling-db", value_name = "DB", allow_negative_numbers = true)]
    ceiling_db: Option<f64>,
    /// Keep the sample pool at its source rates instead of converting it.
    #[arg(long = "no-resample-pool")]
    no_resample_pool: bool,
    /// Sample pool budget in MiB: an SF2 whose samples come to more is loaded
    /// at half the rate, and again until it fits. By default it is sized from
    /// the GPU: three quarters of its video memory, at least 2048.
    #[arg(long = "pool-budget", value_name = "MIB")]
    pool_budget: Option<u64>,
    /// Log per-pass timings.
    #[arg(long)]
    profile: bool,
    /// Stop after this many seconds of output.
    #[arg(long)]
    seconds: Option<f64>,
    /// Force a wgpu backend: vulkan, dx12, metal.
    #[arg(long = "gpu-backend", value_parser = parse_gpu_backend)]
    gpu_backend: Option<String>,
    /// Substring match against the adapter name.
    #[arg(long = "gpu-adapter")]
    gpu_adapter: Option<String>,
    /// Check every block for NaN and Inf even in release builds.
    #[arg(long = "nan-guard")]
    nan_guard: bool,
    /// Write a log of this render into the logs folder beside kestrel: the
    /// settings, where it is every second, and the summary or the error. The
    /// guided renderer and the API always write one. The PC's and the
    /// account's names are left out of it.
    #[arg(long = "log")]
    log: bool,

    /// Report the render to another program instead of the terminal. `json`
    /// writes one JSON object per line on stdout -- the phases, the device,
    /// progress snapshots, and the result last -- and reads control messages
    /// from stdin: {"interval_ms": N}, {"snapshot": true}, {"cancel": true}.
    /// Log lines stay on stderr.
    #[arg(long = "progress", value_name = "FORMAT", value_parser = ["json"])]
    progress: Option<String>,
    /// Milliseconds between progress snapshots under --progress, held to
    /// 10..=60000. 0 sends them only when the reading program asks, and the
    /// reading program can change it while the render runs.
    #[arg(
        long = "progress-interval",
        value_name = "MS",
        default_value_t = 250,
        requires = "progress"
    )]
    progress_interval: u64,

    /// The developer options, on the command line only in a dev build. A
    /// release build renders with their defaults; see `dev_args`.
    #[cfg(feature = "dev")]
    #[command(flatten)]
    dev: DevArgs,
}

/// Options for measuring and debugging the engine rather than for rendering
/// with it: tuning the device passes, switching back to old behaviour for an
/// A/B comparison, the pumping diagnostics. On the command line only in a dev
/// build (`--features dev`); the downloadable zips leave them out, decided
/// 2026-09-19, and render with the defaults below, which is what the same
/// command renders in a dev build.
#[derive(Args, Clone)]
#[command(next_help_heading = "Developer options")]
struct DevArgs {
    /// Frames per workgroup reduction round, and the note-off gate resolution.
    #[arg(long = "reduce-tile", default_value_t = 4)]
    reduce_tile: u32,
    /// Frames between note-off gate checks, and the rate at which channel
    /// controllers and per-voice LFOs update. A multiple of --reduce-tile.
    #[arg(long = "gate-frames", default_value_t = 32)]
    gate_frames: u32,
    /// Invocations per render workgroup.
    #[arg(long = "workgroup", default_value_t = 256)]
    workgroup: u32,
    /// Upper bound on render workgroups; sizes the partial buffer.
    #[arg(long = "render-workgroups", default_value_t = 2048)]
    render_workgroups: u32,
    /// The most voices one submission to the GPU renders, to start from; a
    /// block over it goes up in parts. The render lowers it itself when a part
    /// runs long, and the output does not depend on it.
    #[arg(long = "submit-voices", default_value_t = 4_194_304)]
    submit_voices: u32,
    /// Most voices one note-on may spawn. Caps runaway presets; a stereo
    /// sample is two.
    #[arg(long, default_value_t = 16)]
    layers: u32,
    /// Shape of the envelope's decay stage: exponential or linear.
    #[arg(long = "decay-curve", default_value = "exponential")]
    decay_curve: String,
    /// Shape of the envelope's release stage: exponential or linear.
    #[arg(long = "release-curve", default_value = "exponential")]
    release_curve: String,
    /// Which voice goes when the pool is full: quietest, oldest, or drop-new,
    /// which refuses the new note instead.
    #[arg(long, default_value = "quietest")]
    steal: String,
    /// Which note-ons survive when one block has more of them than the pool
    /// has room for: loudest ranks by whether the note outlives the block and
    /// then by opening amplitude; even thins by position, ignoring both.
    #[arg(long = "admit", default_value = "loudest")]
    admit: String,
    /// Turn the soft limiter off. The same as --limiter off.
    #[arg(long = "no-limiter")]
    no_limiter: bool,
    /// Brickwall lookahead in ms. Also the render latency.
    #[arg(long = "lookahead-ms", default_value_t = 2.0)]
    lookahead_ms: f64,
    /// Leave the mix's DC offset and sub-audio swell in: no high-pass ahead of
    /// the limiter, as before 1.5.0.
    #[arg(long = "no-dc-blocker")]
    no_dc_blocker: bool,
    /// The DC blocker's corner in Hz, a second-order Butterworth high-pass.
    #[arg(long = "dc-blocker-hz", default_value_t = 15.0)]
    dc_blocker_hz: f64,
    /// Brickwall release in ms.
    #[arg(long = "limiter-release-ms", default_value_t = 60.0)]
    limiter_release_ms: f64,
    /// How long the brickwall keeps its gain after a peak before it lets go, in
    /// ms. It stops a steady low note from modulating the gain once a half-cycle,
    /// which is distortion: -31 dB at 30 Hz without it. 0 is the limiter as it
    /// was before the hold existed, exactly.
    #[arg(long = "limiter-hold-ms", default_value_t = 20.0)]
    limiter_hold_ms: f64,
    /// Time constant of the brickwall's sustained stage, in ms. 0, the default,
    /// disables it: it measured worse on saturated black MIDI.
    #[arg(long = "limiter-sustain-ms", default_value_t = 0.0)]
    limiter_sustain_ms: f64,
    /// Detect only sample peaks, not inter-sample ones. Cheaper, lets
    /// inter-sample overshoot through.
    #[arg(long = "no-true-peak")]
    no_true_peak: bool,
    /// Step channel volume and expression at gate-tile boundaries instead of
    /// ramping across them. Restores pre-0.2.5 behaviour exactly, including
    /// the click an abrupt CC7/CC11 move puts in every sounding voice.
    #[arg(long = "no-gain-ramp")]
    no_gain_ramp: bool,
    /// Switch biquad coefficients instantly at gate-tile boundaries instead of
    /// ramping across them. Restores pre-0.2.5 behaviour exactly, including the
    /// filter ringing an abrupt CC71/CC74 move causes.
    #[arg(long = "no-filter-ramp")]
    no_filter_ramp: bool,
    /// Do not evaluate SF2 vibrato and tremolo LFOs. Restores pre-0.2.5
    /// behaviour, in which they were read from the file and discarded.
    #[arg(long = "no-lfo")]
    no_lfo: bool,
    /// Do not evaluate the SF2 modulation envelope. Restores pre-0.2.5
    /// behaviour, in which its generators were read and discarded.
    #[arg(long = "no-mod-env")]
    no_mod_env: bool,
    /// Do not re-sort the voice pool during compaction. Much slower at high
    /// voice counts; only useful for measuring what the sort buys.
    #[arg(long = "no-sort")]
    no_sort: bool,
    /// Send every block to the device, even one with no voice alive and none
    /// admitted. Such a block renders exact zeros either way; this is for
    /// checking that it does.
    #[arg(long = "no-skip-silence")]
    no_skip_silence: bool,
    /// Write one CSV row per block: the admission decision and the level it
    /// produced. This is the diagnostic for block-rate pumping -- the audio is
    /// downstream of these numbers, so read them rather than the waveform.
    #[arg(long = "block-csv", value_name = "PATH")]
    block_csv: Option<PathBuf>,
    /// With --tracks: stop as if cancelled once this many blocks have been
    /// rendered in all, so a render stops at a known place. For trying `kestrel
    /// resume` by hand, and the tests of it.
    #[arg(long = "stop-after-blocks", value_name = "N")]
    stop_after_blocks: Option<u64>,
    /// Compile shaders without automatic bounds clamps. Faster, and unsafe if
    /// anything upstream miscounts.
    #[arg(long = "unchecked-shaders")]
    unchecked_shaders: bool,
    /// Distinct cached entries --`(waveform, release reference)` pairs --
    /// merlin may hold. Also sets the default kernel cache budget.
    #[arg(long = "merlin-entries")]
    merlin_entries: Option<u32>,
    /// Distinct cached waveforms merlin may hold. Far fewer than entries: a
    /// waveform's release buckets share one.
    #[arg(long = "merlin-waves")]
    merlin_waves: Option<u32>,
    /// Kernel cache budget in MiB. Default derives it from `--merlin-entries`.
    #[arg(long = "merlin-cache-mb")]
    merlin_cache_mb: Option<u32>,
    /// Host budget for cached sustain renders in MiB, which is a different
    /// cache from `--merlin-cache-mb`: those are the device's kernel spectra,
    /// these are the CPU renders they are built from. One f32 per frame per
    /// waveform, so a file wanting 76,912 of them held 21.5 GiB before this
    /// existed. Zero is unlimited. Lowering it trades RAM for build time.
    #[arg(long = "merlin-host-mb")]
    merlin_host_mb: Option<u32>,
    /// Build merlin's sustain waveforms on the device in batches (on) or one at
    /// a time on the CPU (off, the default until the device is faster).
    #[arg(long = "merlin-gpu-build", value_name = "on|off", value_parser = parse_on_off)]
    merlin_gpu_build: Option<bool>,
    /// Notes a waveform must be asked for before merlin gives it a kernel;
    /// everything below this renders on the ordinary per-voice path. This is
    /// the per-voice fallback. 0 convolves everything, which is what a null
    /// test against the pure convolution path wants. Default 256, from the
    /// measured use-count distribution: it routes 87% of one test file's
    /// entries and moves 2.5% of its notes.
    #[arg(long = "merlin-promote-after")]
    merlin_promote_after: Option<u32>,
    /// Price the per-entry tail correction for CC7 without changing a sample:
    /// counts the impulses it would fire and the (entry, channel) pairs live
    /// when a channel's gain moves. See option 2 of the design.
    #[arg(long = "merlin-probe-tails")]
    merlin_probe_tails: bool,
    /// Cap one kernel at this many milliseconds. Default takes the bank's
    /// longest release, which is what a kernel actually holds; capping below it
    /// truncates the release rather than shortening the note.
    #[arg(long = "merlin-kernel-ms")]
    merlin_kernel_ms: Option<f64>,
    /// Merlin's longest note, in milliseconds. Notes held longer are clamped to
    /// it, never dropped. Costs `waves * ms * 48 * 4 B` of VRAM.
    #[arg(long = "merlin-head-ms")]
    merlin_head_ms: Option<f64>,
    /// Ceiling on firing *rows* in one partition step -- not the entry count,
    /// and larger, since an entry heard on several velocity buses takes a row
    /// on each. Costs about 50 MiB per thousand rows across three buffers.
    #[arg(long = "merlin-fired")]
    merlin_fired: Option<u32>,
    /// Ceiling on impulses in one partition step. A note is one impulse per
    /// stereo layer per bus, so four, and head corrections share the buffer.
    #[arg(long = "merlin-impulses")]
    merlin_impulses: Option<u32>,
    /// Release buckets per waveform. More buckets means a narrower bucket, which
    /// is a shorter emit lag and so less host memory held in flight -- and more
    /// distinct entries, which is more kernel cache. Nothing else in merlin
    /// trades those two against each other.
    #[arg(long = "merlin-release-buckets")]
    merlin_release_buckets: Option<u32>,
    /// Seconds of release the buckets span. Notes held longer all land in the
    /// last bucket, so lowering this caps `Dj` for long notes and makes section
    /// 3b's scalar amplify harder; raising it widens every bucket.
    #[arg(long = "merlin-release-tail")]
    merlin_release_tail: Option<f64>,
    /// Pretend one storage binding holds only this many KiB, forcing merlin's
    /// two note-sized staging lists to scatter in several passes. A debugging
    /// knob: the default is the adapter's real limit, and the chunked path is
    /// bit-identical to the single-pass one.
    #[arg(long = "merlin-max-binding-kb")]
    merlin_max_binding_kb: Option<u32>,
    /// Round channel bend to this many cents before it reaches merlin's cache
    /// key. Zero, the default, is exact. Trades pitch accuracy for entries, and
    /// a null test measures this knob rather than the convolution unless it is
    /// zero.
    #[arg(long = "merlin-bend-cents")]
    merlin_bend_cents: Option<f64>,
    /// Round merlin's filter cutoffs to this many cents, so notes share
    /// buses. The default is 400, which the per-key render measured and the
    /// user could not tell from exact; zero is exact. A null test measures this
    /// knob rather than the render unless it is zero.
    #[arg(long = "merlin-filter-cents")]
    merlin_filter_cents: Option<f64>,
    /// Run key-major merlin's bucket pass instead of merlin: every note filed
    /// by key with its length, silence written, a summary logged. No GPU.
    #[arg(long = "merlin-bucket-pass")]
    merlin_bucket_pass: bool,
    /// Render with the older time-major merlin, which walks the file in order
    /// and holds the voices that sound together, in place of the per-key render
    /// that `--backend merlin` is. Kept for comparison until it is retired.
    #[arg(long = "merlin-time-major", hide = true)]
    merlin_time_major: bool,
    /// Merlin: a (block, entry) pair with fewer impulses than
    /// this is added in the time domain, not transformed. 0 transforms all.
    #[arg(long = "merlin-km-direct-below")]
    merlin_km_direct_below: Option<u32>,
    /// Merlin: frames of a sustain segment, which plays a still
    /// note's body as kernels. 0 leaves every body on its head.
    #[arg(long = "merlin-km-segment")]
    merlin_km_segment: Option<u32>,
    /// Merlin: frames of sustains one pool on the device holds.
    #[arg(long = "merlin-km-pool-frames")]
    merlin_km_pool_frames: Option<u32>,
    /// Merlin: records of a key planned at once.
    #[arg(long = "merlin-km-plan-records")]
    merlin_km_plan_records: Option<u32>,
    /// Merlin's notes under a bend keep it as it moves, read back through the
    /// channel's warped time (a user's resampling idea), so their envelopes stretch
    /// with it. On by default; this is the way back to a bend fixed at the
    /// note-on, for comparing.
    #[arg(long = "merlin-no-warp", hide = true)]
    merlin_no_warp: bool,
    /// Merlin's notes under a moving channel volume, expression or pan follow
    /// it, the pass multiplied by the channel's gain. On by default; this is
    /// the way back to a gain fixed at the note-on and the note-off, for
    /// comparing.
    #[arg(long = "merlin-no-gain-curves", hide = true)]
    merlin_no_gain_curves: bool,
    /// Merlin's notes under the channel LFOs (CC1, CC76, CC77, CC92) follow
    /// them. On by default; this ignores them, for comparing.
    #[arg(long = "merlin-no-lfo", hide = true)]
    merlin_no_lfo: bool,
    /// Merlin's notes under a moving CC74 or CC71 follow it with their filter.
    /// On by default; this keeps the filter a note was struck with, for
    /// comparing.
    #[arg(long = "merlin-no-filter-follow", hide = true)]
    merlin_no_filter_follow: bool,
    /// Merlin's notes glide (portamento: CC5, CC65, CC84) as the per-voice
    /// backends' do. On by default; this plays them at their own pitch and
    /// flags them, for comparing.
    #[arg(long = "merlin-no-portamento", hide = true)]
    merlin_no_portamento: bool,
    /// Merlin's release tails follow CC72 (the note-off's value, and changes
    /// during the tail). On by default; this keeps the note-on's, for comparing.
    #[arg(long = "merlin-no-release-follow", hide = true)]
    merlin_no_release_follow: bool,
    /// Merlin's attacks and decays follow CC73 and CC75 under a sounding note.
    /// On by default; this keeps the note-on's, for comparing.
    #[arg(long = "merlin-no-envelope-follow", hide = true)]
    merlin_no_envelope_follow: bool,
    /// Merlin releases a note let go mid-attack or mid-decay exactly. On by
    /// default; this keeps the approximation, for comparing.
    #[arg(long = "merlin-no-early-release", hide = true)]
    merlin_no_early_release: bool,
    /// Merlin: note-ons of one key past which it is streamed.
    #[arg(long = "merlin-km-stream-notes")]
    merlin_km_stream_notes: Option<u32>,
    /// Merlin: records of a streamed key held in memory.
    #[arg(long = "merlin-km-stream-held")]
    merlin_km_stream_held: Option<u32>,
    /// Merlin: records of a streamed key handed over at a time.
    #[arg(long = "merlin-km-stream-part")]
    merlin_km_stream_part: Option<u32>,
    /// The bucket store's memory in MiB, past which it spills to a file. Zero,
    /// the default, is a sixteenth of total RAM, 256 MiB to 2 GiB.
    #[arg(long = "merlin-bucket-mb")]
    merlin_bucket_mb: Option<u32>,
    /// Log an order-free digest of every note merlin plans (or, with
    /// --merlin-bucket-pass, of every note it says merlin would plan).
    #[arg(long = "merlin-digest")]
    merlin_digest: bool,
    /// Pin how many distinct biquads merlin holds. Leave it out: by default the
    /// count starts at the soundfont's own filters and grows as a file needs
    /// more, up to what the card's ring holds at the soundfont's deepest
    /// kernel. Pinning allocates every bus up front, and a count too high for
    /// the soundfont cuts its release tails short.
    #[arg(long = "merlin-filters")]
    merlin_filters: Option<u32>,
    /// Hold each of the sample pool's device buffers to this many MiB, so a
    /// pool that fits one binding is split anyway; 0 is the adapter's binding.
    /// For checking a split render against the one-buffer render it must
    /// match byte for byte.
    #[arg(long = "pool-part-mib", default_value_t = 0)]
    pool_part_mib: u64,
    /// With coalescing on: the memory the look-ahead may hold, in MiB, before it
    /// renders the oldest note it is still waiting to see released unmerged.
    /// 8 bytes a note-on read ahead, 12 more a run of them waiting for release.
    #[arg(long = "coalesce-budget-mib", value_name = "MIB",
        default_value_t = kestrel::config::COALESCE_BUDGET_DEFAULT >> 20,
        value_parser = clap::value_parser!(u64).range(1..=kestrel::config::COALESCE_BUDGET_MAX >> 20))]
    coalesce_budget_mib: u64,
    /// With coalescing on: also merge note-ons that differ only in when they end.
    #[arg(long = "coalesce-lengths", value_name = "on|off", default_value = "on",
        value_parser = parse_on_off, action = clap::ArgAction::Set)]
    coalesce_lengths: bool,
    /// With coalescing on: also merge note-ons that differ only in velocity, where
    /// the soundfont's filter does not follow it.
    #[arg(long = "coalesce-velocities", value_name = "on|off", default_value = "off",
        value_parser = parse_on_off, action = clap::ArgAction::Set)]
    coalesce_velocities: bool,
    /// With coalescing on: also merge the same note on different channels, where
    /// their controllers agree until it has died away.
    #[arg(long = "coalesce-channels", value_name = "on|off", default_value = "off",
        value_parser = parse_on_off, action = clap::ArgAction::Set)]
    coalesce_channels: bool,
    /// With coalescing on: make a voice that stands for many note-ons harder to
    /// steal than one that stands for one.
    #[arg(long = "steal-weight", value_name = "on|off", default_value = "off",
        value_parser = parse_on_off, action = clap::ArgAction::Set)]
    steal_weight: bool,
    /// Threads beside the drain's own that read the MIDI for it. 0 reads it all
    /// on the drain's thread, as before 2026-10-16. The same bytes on any number.
    #[arg(long = "drain-threads", value_name = "N", default_value_t = kestrel::Config::default().drain_threads)]
    drain_threads: usize,
    /// Tracks one of those threads merges before a reading of the file gets
    /// another, up to --drain-threads. 1 (or 0) gives every file all of them.
    #[arg(long = "drain-tracks-per-worker", value_name = "TRACKS",
        default_value_t = kestrel::Config::default().drain_tracks_per_worker)]
    drain_tracks_per_worker: usize,
}

impl DevArgs {
    /// Every developer option at its default, read by parsing an empty command
    /// line against the definition above rather than written out a second
    /// time, so a release build cannot drift from what a dev build renders.
    #[cfg_attr(all(feature = "dev", not(test)), allow(dead_code))]
    fn defaults() -> Self {
        use clap::FromArgMatches;
        let cmd = DevArgs::augment_args(clap::Command::new("dev"));
        DevArgs::from_arg_matches(&cmd.get_matches_from(["dev"]))
            .expect("every developer option has a default")
    }
}

/// `--coalesce on|off`. A bare `--coalesce` is `on`, which is what it meant when
/// it was a switch, so a command line written then still parses.
fn parse_on_off(s: &str) -> std::result::Result<bool, String> {
    match s.to_ascii_lowercase().as_str() {
        "on" | "yes" | "true" => Ok(true),
        "off" | "no" | "false" => Ok(false),
        _ => Err(format!("'{s}' is not on or off")),
    }
}

/// `--volume`: a percentage from 0 to 200, with or without a trailing `%`.
///
/// A negative number is refused with what it would be as decibels, because a
/// decibel value is the likeliest thing someone typing one meant.
fn parse_volume(s: &str) -> std::result::Result<f32, String> {
    let v: f32 = s
        .trim()
        .trim_end_matches('%')
        .trim_end()
        .parse()
        .map_err(|_| format!("{s:?} is not a percentage; 100 leaves the mix as it is"))?;
    if v.is_nan() || v < 0.0 {
        let as_db = if v.is_finite() {
            let pct = 100.0 * 10f32.powf(v / 20.0);
            let pct = if pct >= 1.0 { format!("{pct:.1}") } else { format!("{pct:.3}") };
            format!("; {s} dB would be --volume {pct}")
        } else {
            String::new()
        };
        return Err(format!("volume is a percentage from 0 to 200, not {s}{as_db}"));
    }
    if v > 200.0 {
        return Err(format!("volume is at most 200, twice as loud, not {s}"));
    }
    Ok(v)
}

/// `--gpu-backend`: refused here if it is not a name the device layer knows,
/// with the names it could be, instead of after the soundfont has loaded.
fn parse_gpu_backend(s: &str) -> std::result::Result<String, String> {
    if gpu::backend_known(s) {
        Ok(s.to_string())
    } else if matches!(s.to_ascii_lowercase().as_str(), "gl" | "opengl") {
        Err("OpenGL is no longer supported; use vulkan, dx12 or metal, or --backend cpu".into())
    } else {
        Err(format!("{s:?} is not a GPU backend; use vulkan, dx12 or metal"))
    }
}

impl RenderArgs {
    /// The developer options: as typed in a dev build, their defaults in a
    /// release build, which does not take them.
    fn dev_args(&self) -> DevArgs {
        #[cfg(feature = "dev")]
        return self.dev.clone();
        #[cfg(not(feature = "dev"))]
        return DevArgs::defaults();
    }

    /// The player to simulate, when any of the `--rts` flags asks for one.
    fn rts_settings(&self) -> Option<kestrel::rts::Settings> {
        let d = kestrel::rts::Settings::default();
        let asked = self.rts
            || self.rts_hz.is_some()
            || self.rts_tol.is_some()
            || self.rts_hitch.is_some()
            || self.rts_seed.is_some();
        asked.then(|| kestrel::rts::Settings {
            hz: self.rts_hz.unwrap_or(d.hz),
            tolerance: self.rts_tol.unwrap_or(d.tolerance),
            seed: self.rts_seed.unwrap_or(d.seed),
            hitches: self.rts_hitch.unwrap_or(d.hitches),
        })
    }

    fn to_config(&self) -> Result<(Config, BackendKind)> {
        let dev = self.dev_args();
        let rts = self.rts_settings();
        let mut cfg = Config {
            phase: kestrel::phase::PhaseSettings {
                mode: if self.phase_mode == "analytic" { kestrel::phase::PhaseMode::Analytic }
                    else { kestrel::phase::PhaseMode::Baseline },
                strength: self.phase_strength,
                seed: self.phase_seed,
                pool_size: self.phase_pool,
                continuous: self.phase_continuous,
                preserve_attack_ms: self.phase_preserve_attack_ms,
                cache_budget_bytes: self.phase_cache_mib.checked_mul(1 << 20)
                    .context("phase-cache-mib is too large")?,
                scratch_budget_bytes: self.phase_scratch_mib.checked_mul(1 << 20)
                    .context("phase-scratch-mib is too large")?,
            },
            sample_rate: self.rate,
            block_frames: self.block,
            reduce_tile: dev.reduce_tile,
            gate_frames: dev.gate_frames,
            workgroup_size: dev.workgroup,
            max_render_workgroups: dev.render_workgroups,
            submit_voices: dev.submit_voices,
            max_voices: self.max_voices,
            max_layers: dev.layers,
            max_steal_percent: self.steal_percent,
            min_velocity: self.min_velocity,
            note_grid: self.note_grid || rts.is_some(),
            instant_notes: rts.is_some(),
            tempo_timing: kestrel::midi::TempoTiming::parse(&self.tempo_timing)
                .with_context(|| format!("unknown tempo timing {:?}", self.tempo_timing))?,
            rts,
            edo31: self.edo31,
            // No flag lays a tuning over every key: `--edo`, `--scala`, `--kbm` and
            // `--tuning-ref` were retired before 1.3.0 shipped, since the only files
            // played are written for the 31-EDO template, which is `--31edo`.
            tuning: None,
            // `--mts-notes` was retired with the tuning flags: BASSMIDI ignores single-note
            // and bulk tuning messages, and so does Kestrel.
            mts_notes: false,
            master_volume: self.volume / 100.0,
            dc_blocker: !dev.no_dc_blocker,
            dc_blocker_hz: dev.dc_blocker_hz,
            limiter: !dev.no_limiter,
            // `None` here means "not chosen yet". `render` fills it in from
            // the output container, which `to_config` cannot see.
            limiter_ceiling_db: self.ceiling_db.unwrap_or(0.0),
            limiter_lookahead_ms: dev.lookahead_ms,
            limiter_release_ms: dev.limiter_release_ms,
            limiter_sustain_ms: dev.limiter_sustain_ms,
            limiter_hold_ms: dev.limiter_hold_ms,
            limiter_true_peak: !dev.no_true_peak,
            font_filter: !self.no_filter,
            gain_ramp: !dev.no_gain_ramp,
            filter_ramp: !dev.no_filter_ramp,
            lfo_enabled: !dev.no_lfo,
            mod_env_enabled: !dev.no_mod_env,
            sort_voices: !dev.no_sort,
            skip_silence: !dev.no_skip_silence,
            coalesce: self.coalesce,
            coalesce_lengths: dev.coalesce_lengths,
            coalesce_velocities: dev.coalesce_velocities,
            coalesce_channels: dev.coalesce_channels,
            steal_weight: dev.steal_weight,
            coalesce_budget: dev.coalesce_budget_mib << 20,
            drain_threads: dev.drain_threads,
            drain_tracks_per_worker: dev.drain_tracks_per_worker,
            resample_pool: !self.no_resample_pool,
            profile: self.profile,
            gpu_backend: self.gpu_backend.clone(),
            gpu_adapter: self.gpu_adapter.clone(),
            ..Default::default()
        };
        // Until 0.3.0 this was a linear gain, so a script written then passes
        // something like 0.5 and would now render 46 dB down without a word.
        if self.volume > 0.0 && self.volume <= 2.0 {
            log::warn!(
                "--volume {v} is {v}% of the mix ({:.1} dB). It is a percentage now; a value \
                 from the old linear scale needs multiplying by 100",
                20.0 * (self.volume / 100.0).log10(),
                v = self.volume
            );
        }
        if self.nan_guard {
            cfg.nan_guard = true;
        }
        cfg.unchecked_shaders = dev.unchecked_shaders;
        if let Some(e) = dev.merlin_entries {
            cfg.merlin_max_entries = e;
        }
        if let Some(w) = dev.merlin_waves {
            cfg.merlin_max_waves = w;
        }
        if let Some(mb) = dev.merlin_host_mb {
            cfg.merlin_host_mb = mb;
        }
        if let Some(on) = dev.merlin_gpu_build {
            cfg.merlin_gpu_build = on;
        }
        if let Some(n) = dev.merlin_promote_after {
            cfg.merlin_promote_after = n;
        }
        cfg.merlin_probe_tails = dev.merlin_probe_tails;
        if let Some(mb) = dev.merlin_cache_mb {
            cfg.merlin_cache_mb = mb;
        }
        if let Some(ms) = dev.merlin_kernel_ms {
            cfg.merlin_kernel_frames = (ms * cfg.sample_rate as f64 / 1000.0) as u32;
        }
        if let Some(ms) = dev.merlin_head_ms {
            cfg.merlin_head_frames = (ms * cfg.sample_rate as f64 / 1000.0) as u32;
        }
        if let Some(f) = dev.merlin_fired {
            cfg.merlin_max_fired = f;
        }
        if let Some(i) = dev.merlin_impulses {
            cfg.merlin_max_impulses = i;
        }
        if let Some(k) = dev.merlin_max_binding_kb {
            cfg.merlin_max_binding_kb = k;
        }
        if let Some(b) = dev.merlin_release_buckets {
            cfg.merlin_release_buckets = b;
        }
        if let Some(t) = dev.merlin_release_tail {
            cfg.merlin_release_tail = t;
        }
        if let Some(c) = dev.merlin_bend_cents {
            cfg.merlin_bend_cents = c;
        }
        // What `--backend merlin` is: the per-key render on the device, from
        // merlin's own key parser, with the filters on a grid of 400 cents
        // (`merlin::plan::bus_filter`; the user could not tell it from exact,
        // 2026-10-31). `Config::default()` keeps the older path for library
        // callers and tests, as it keeps the brickwall limiter.
        let per_key = self.backend == "merlin" && !dev.merlin_time_major;
        if per_key {
            cfg.merlin_key_major = true;
            cfg.merlin_key_major_gpu = true;
            cfg.merlin_key_parse = true;
            cfg.merlin_filter_cents = 400.0;
            // A note under a moving bend follows it (the user, 2026-11-02).
            cfg.merlin_km_warp = !dev.merlin_no_warp;
            // A note under a moving channel gain follows it (the user,
            // 2026-11-05, after a large file's CC7 ducking was lost).
            cfg.merlin_km_gain = !dev.merlin_no_gain_curves;
            // And the channel LFOs, through those two (the user, 2026-11-06).
            cfg.merlin_km_lfo = !dev.merlin_no_lfo;
            // And CC74/CC71 under a sounding note (the user, 2026-11-06).
            cfg.merlin_km_filter = !dev.merlin_no_filter_follow;
            // And portamento (the user, 2026-11-07).
            cfg.merlin_km_porta = !dev.merlin_no_portamento;
            // And CC72 under a sounding note (the user, 2026-11-07).
            cfg.merlin_km_release = !dev.merlin_no_release_follow;
            // And CC73/CC75 (the user, 2026-11-07).
            cfg.merlin_km_envelope = !dev.merlin_no_envelope_follow;
            // And notes let go before their envelope settles (2026-11-07).
            cfg.merlin_km_early_release = !dev.merlin_no_early_release;
        }
        if let Some(c) = dev.merlin_filter_cents {
            cfg.merlin_filter_cents = c;
        }
        cfg.merlin_bucket_pass = dev.merlin_bucket_pass;
        if let Some(n) = dev.merlin_km_direct_below {
            cfg.merlin_km_direct_below = n;
        }
        if let Some(n) = dev.merlin_km_segment {
            cfg.merlin_km_segment = n;
        }
        if let Some(n) = dev.merlin_km_pool_frames {
            cfg.merlin_km_pool_frames = n;
        }
        if let Some(n) = dev.merlin_km_plan_records {
            cfg.merlin_km_plan_records = n;
        }
        if let Some(n) = dev.merlin_km_stream_notes {
            cfg.merlin_km_stream_notes = n;
        }
        if let Some(n) = dev.merlin_km_stream_held {
            cfg.merlin_km_stream_held = n;
        }
        if let Some(n) = dev.merlin_km_stream_part {
            cfg.merlin_km_stream_part = n;
        }
        if let Some(mb) = dev.merlin_bucket_mb {
            cfg.merlin_bucket_mb = mb;
        }
        cfg.merlin_digest = dev.merlin_digest;
        if let Some(f) = dev.merlin_filters {
            cfg.merlin_max_filters = f;
        }
        cfg.pool_part_bytes = dev.pool_part_mib << 20;
        // After the adapter flags, which it sizes for.
        cfg.sample_pool_budget = match self.pool_budget {
            Some(mib) => mib << 20,
            None => kestrel::gpu::auto_pool_budget(&cfg),
        };
        cfg.interpolation = Interpolation::parse(&self.interp)
            .with_context(|| format!("unknown interpolation {:?}", self.interp))?;
        cfg.decay_curve = EnvelopeCurve::parse(&dev.decay_curve)
            .with_context(|| format!("unknown decay curve {:?}", dev.decay_curve))?;
        cfg.release_curve = EnvelopeCurve::parse(&dev.release_curve)
            .with_context(|| format!("unknown release curve {:?}", dev.release_curve))?;
        cfg.limiter_mode = LimiterMode::parse(&self.limiter)
            .with_context(|| format!("unknown limiter {:?}", self.limiter))?;
        if dev.no_limiter {
            cfg.limiter_mode = LimiterMode::Off;
        }
        // The raw mix is only observable when nothing bounds it and the
        // container can hold it. `--limiter off --format float32` is that
        // pair, and it is the pair people reach for to measure what the synth
        // actually produced -- so the final clamp comes off for it and stays
        // on everywhere else. pcm16 has no representation for |x| > 1, so it
        // keeps the clamp whatever the limiter is doing.
        // `--no-limiter` and `--limiter off` are two spellings of the same
        // thing and both have to count, or the flag people actually type is
        // the one that keeps clipping.
        let unlimited = !cfg.limiter || cfg.limiter_mode == LimiterMode::Off;
        cfg.clamp_output = !(unlimited && self.format == "float32");

        cfg.steal_rule = StealRule::parse(&dev.steal)
            .with_context(|| format!("unknown steal rule {:?}", dev.steal))?;
        cfg.admit_rule = AdmitRule::parse(&dev.admit)
            .with_context(|| format!("unknown admit rule {:?}", dev.admit))?;
        cfg.validate()?;
        let kind = match self.backend.as_str() {
            "cpu" => BackendKind::Cpu,
            "merlin" => BackendKind::Merlin,
            _ => BackendKind::Gpu,
        };
        Ok((cfg, kind))
    }
}

/// Which front end a command line gets.
#[derive(Debug, PartialEq, Eq)]
enum Route {
    /// No arguments: the guided renderer.
    Guided,
    /// The Extras window the guided renderer opens, and the process it came
    /// from.
    Extras(Option<u32>),
    /// Merlin's own window.
    Merlin,
    /// Arguments without `--force-cli`: a pointer to the guided renderer.
    Notice,
    /// `--force-cli`, or a request for help or the version.
    Cli,
}

fn route(args: &[OsString]) -> Route {
    let is = |a: &OsString, s: &str| a.to_str() == Some(s);
    if args.is_empty() {
        return Route::Guided;
    }
    if args.len() == 1 && is(&args[0], tui::extras::FLAG) {
        return Route::Extras(None);
    }
    if args.len() == 3 && is(&args[0], tui::extras::FLAG) && is(&args[1], tui::extras::PARENT) {
        if let Some(pid) = args[2].to_str().and_then(|p| p.parse().ok()) {
            return Route::Extras(Some(pid));
        }
    }
    if args.len() == 1 && is(&args[0], tui::merlin::FLAG) {
        return Route::Merlin;
    }
    if args.iter().any(|a| is(a, "--force-cli")) {
        return Route::Cli;
    }
    // Help and the version are how anyone finds `--force-cli` in the first
    // place, so they are never refused.
    let asks = |a: &OsString| matches!(a.to_str(), Some("-h" | "--help" | "-V" | "--version"));
    if args.iter().all(asks) || is(&args[0], "help") {
        return Route::Cli;
    }
    Route::Notice
}

/// Log every render from here on, each with a watcher, and chain the log's
/// panic hook ahead of whatever hook is set now: call it after a front end
/// sets its own.
pub(crate) fn start_falconeye(front_end: &'static str) {
    kestrel::falconeye::renderlog::enable(front_end);
    if let Ok(exe) = std::env::current_exe() {
        kestrel::falconeye::renderlog::enable_watch(exe);
    }
    kestrel::falconeye::renderlog::install_panic_hook();
}

/// The command line's logger: stderr as `RUST_LOG` filters it, and the render
/// log, which keeps Kestrel's info whatever stderr shows.
struct Tee(env_logger::Logger);

impl log::Log for Tee {
    fn enabled(&self, m: &log::Metadata) -> bool {
        self.0.enabled(m) || kestrel::falconeye::renderlog::wants(m.level(), m.target())
    }

    fn log(&self, r: &log::Record) {
        // `env_logger` applies its own filter here.
        self.0.log(r);
        kestrel::falconeye::renderlog::record(r.level(), r.target(), r.args());
    }

    fn flush(&self) {
        self.0.flush();
    }
}

fn main() -> Result<()> {
    // Every front end lists GPU adapters a backend a process, so a driver that
    // crashes while listing costs that backend and not Kestrel (`gpu::listing`).
    if let Ok(exe) = std::env::current_exe() {
        kestrel::gpu::listing::isolate_with(exe);
    }
    let raw: Vec<OsString> = std::env::args_os().skip(1).collect();
    match route(&raw) {
        Route::Guided => return tui::run(),
        Route::Extras(parent) => return tui::extras::run(parent),
        Route::Merlin => return tui::merlin::run(),
        Route::Notice => {
            tui::notice(&raw);
            std::process::exit(2);
        }
        Route::Cli => {}
    }

    let cli = Cli::parse();
    // The API writes its log records as JSON lines of its own, so stdout
    // carries nothing that is not a protocol line.
    if matches!(cli.cmd, Cmd::Api) {
        return api::run();
    }
    let inner = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(LOG_FILTER))
        .format_timestamp(None)
        .build();
    let max = inner.filter().max(log::LevelFilter::Info);
    if log::set_boxed_logger(Box::new(Tee(inner))).is_ok() {
        log::set_max_level(max);
    }

    match cli.cmd {
        Cmd::Api => unreachable!("handled above, before the logger"),
        Cmd::Render(args) => render::render_cli(args),
        Cmd::Batch { file } => render::batch_cli(&file),
        Cmd::Resume { file } => render::resume_cli(&file),
        Cmd::Info {
            path,
            block,
            rate,
            sf_layers,
            sf_release,
            soundfont,
        } => info(path, block, rate, sf_layers, sf_release, soundfont),
        Cmd::Slice { midi, slices, out } => slice(midi, slices, out),
        Cmd::Tracks {
            midi,
            jobs,
            rate,
            min_velocity,
        } => tracks(midi, jobs, rate, min_velocity),
        #[cfg(feature = "dev")]
        Cmd::Null { a, b, threshold } => null(a, b, threshold),
        Cmd::GpuInfo { gpu_backend } => gpu::print_adapters(gpu_backend.as_deref()),
        Cmd::FfmpegInfo { ffmpeg } => ffmpeg_info(ffmpeg),
        Cmd::CheckUpdate => update::run_cli(),
        Cmd::GetFfmpeg {
            dry_run,
            yes,
            accept_hash,
            dir,
        } => get_ffmpeg(dry_run, yes, accept_hash, dir),
        Cmd::Falconeye { pid, log, subject } => kestrel::falconeye::watch::run(&log, pid, &subject),
        Cmd::ListAdapters { backend } => kestrel::gpu::listing::serve(&backend),
        Cmd::FalconeyeSystem { out } => kestrel::falconeye::system::collect(&out),
        Cmd::FalconeyeSelftest { adapter, backend, max_voices, sf } => {
            kestrel::falconeye::selftest::serve(&sf, &adapter, &backend, max_voices)
        }
        Cmd::Report { no_self_test, out, system, gpu_backend } => {
            eprintln!("{}\n", kestrel::falconeye::report::HEADER);
            let path = kestrel::falconeye::report::build(
                kestrel::falconeye::report::Options {
                    self_test: !no_self_test,
                    extra: vec![settings::report_section()],
                    out_dir: out,
                    elevate_with: if system { Some(std::env::current_exe()?) } else { None },
                    isolate_with: std::env::current_exe().ok(),
                    gpu_backend,
                },
                &mut |l| eprintln!("{l}"),
            )?;
            println!("{}", path.display());
            Ok(())
        }
        #[cfg(feature = "dev")]
        Cmd::GenAssets {
            dir,
            big_mb,
            sustained,
        } => gen_assets(dir, big_mb, sustained),
    }
}

/// Fetch an ffmpeg, verify it, and install it beside this executable.
///
/// The order is the point: **the digest is checked before anything is
/// extracted, and extraction happens before anything is executed.** A download
/// that fails verification is deleted without ever being unpacked.
fn get_ffmpeg(
    dry_run: bool,
    yes: bool,
    accept_hash: Option<String>,
    dir: Option<PathBuf>,
) -> Result<()> {
    use kestrel::ffmpeg;

    let release = ffmpeg::release_for_host().with_context(|| {
        format!(
            "no ffmpeg build is listed for this platform ({} {}).\n\
             Install ffmpeg yourself and it will be found on PATH.",
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    })?;
    let dest = match dir {
        Some(d) => d,
        None => ffmpeg::install_dir()?,
    };

    // Everything the operator needs in order to say no, before anything is
    // fetched. Licence included: this is a GPL binary being placed next to an
    // MPL program, which is a thing to be told rather than to discover.
    println!("platform  {}", release.platform);
    println!("url       {}", release.url);
    println!("origin    {}", release.origin);
    println!("licence   {}", release.license);
    println!("size      {}", release.size_hint);
    println!("install   {}", dest.join(ffmpeg::exe_name()).display());
    println!(
        "verify    {}",
        match (&accept_hash, release.sha256) {
            (Some(h), _) => format!("SHA-256 must equal {h}"),
            (None, Some(h)) => format!("SHA-256 must equal the pinned {h}"),
            (None, None) => "NO DIGEST GIVEN -- the download will be refused".to_string(),
        }
    );

    if dry_run {
        println!("\ndry run: nothing downloaded");
        return Ok(());
    }

    if !yes {
        use std::io::Write;
        print!("\nDownload and install this? [y/N] ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        // EOF means no controlling terminal, which is exactly when an
        // unattended fetch would be worst. Refusing is the safe reading.
        if std::io::stdin().read_line(&mut line).is_err() || !line.trim().eq_ignore_ascii_case("y")
        {
            bail!("cancelled");
        }
    }

    std::fs::create_dir_all(&dest).with_context(|| format!("creating {}", dest.display()))?;
    // Into the destination, not the system temp directory: a 40 MB archive
    // should fail on the volume it is going to live on, not after crossing one.
    let archive = dest.join("ffmpeg-download.part");

    println!("\ndownloading...");
    ffmpeg::download(release.url, &archive)?;
    let size = std::fs::metadata(&archive).map(|m| m.len()).unwrap_or(0);
    println!("got {:.1} MiB", size as f64 / 1048576.0);

    print!("verifying... ");
    use std::io::Write as _;
    std::io::stdout().flush().ok();
    let got = ffmpeg::sha256::hex_of_file(&archive)?;
    println!("{got}");

    if let Err(e) = ffmpeg::verify(release, &got, accept_hash.as_deref()) {
        // An unverified archive is not left lying around to be picked up by a
        // later run or a curious operator.
        let _ = std::fs::remove_file(&archive);
        return Err(e);
    }

    println!("extracting {}...", ffmpeg::exe_name());
    let installed = ffmpeg::extract_binary(&archive, &dest)?;
    let _ = std::fs::remove_file(&archive);

    // Only now is it run, and only to confirm it is what it claims to be and
    // can encode what the presets need.
    let f = ffmpeg::probe(&installed, ffmpeg::Source::BesideExe)?;
    println!("\ninstalled {}", installed.display());
    println!("version   {}", f.version);

    let missing = f.missing_encoders()?;
    if missing.is_empty() {
        println!("every container Kestrel encodes is available");
    } else {
        println!(
            "warning: this build cannot write {}",
            missing
                .iter()
                .map(|m| format!(".{}", m.ext))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    println!("\nKestrel will now find this automatically; no flags needed.");
    Ok(())
}

/// Report the ffmpeg that encoded output would use.
///
/// Exits non-zero when there is none, or when the build is missing an encoder
/// a 0.3.0 preset needs, so it is usable as a setup check in a script rather
/// than only as something to read.
fn ffmpeg_info(explicit: Option<PathBuf>) -> Result<()> {
    let f = kestrel::ffmpeg::find(explicit.as_deref())?;
    println!("ffmpeg  {}", f.path.display());
    println!("found   via {}", f.source.describe());
    println!("version {}", f.version);

    // `FFMPEG` losing to `--ffmpeg` is correct, but silently is not: someone
    // debugging why their override "did nothing" should be told the other one
    // exists and is being ignored.
    if f.source == kestrel::ffmpeg::Source::Flag {
        if let Some(v) = std::env::var_os("FFMPEG") {
            if !v.is_empty() {
                println!(
                    "note    FFMPEG is also set ({}); --ffmpeg wins",
                    PathBuf::from(v).display()
                );
            }
        }
    }

    let missing = f.missing_encoders()?;
    println!();
    for p in kestrel::ffmpeg::PRESETS {
        let ok = !missing.iter().any(|m| m.ext == p.ext);
        println!(
            "  .{:<5} {:<12} {:<8} {}",
            p.ext,
            p.encoder,
            if ok { "present" } else { "MISSING" },
            p.note
        );
    }

    if !missing.is_empty() {
        println!();
        bail!(
            "this ffmpeg cannot write {}; it was built without {}",
            missing
                .iter()
                .map(|m| format!(".{}", m.ext))
                .collect::<Vec<_>>()
                .join(", "),
            missing
                .iter()
                .map(|m| m.encoder)
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    println!("\nevery container Kestrel encodes is available");
    Ok(())
}

/// `kestrel tracks`: the per-track scan, as a table.
fn tracks(midi: PathBuf, jobs: usize, rate: u32, min_velocity: Option<u8>) -> Result<()> {
    use kestrel::tracks::{self, TrackKind};
    use tui::style::{audio_clock, thousands};

    let t0 = std::time::Instant::now();
    let s = tracks::scan(&midi, jobs, None)?;
    let took = t0.elapsed().as_secs_f64();
    let threads = tracks::jobs_for(jobs, s.tracks.len());

    // Every tick the table shows, converted in one pass over the tempo map.
    let mut ticks = vec![s.end_tick()];
    for t in &s.tracks {
        ticks.push(t.first_note.unwrap_or(0));
        ticks.push(t.last_note.unwrap_or(0));
    }
    let secs: Vec<f64> = s.frames_at(&ticks, rate, kestrel::midi::TempoTiming::default()).iter().map(|f| f / rate as f64).collect();

    let name = midi
        .file_name()
        .map_or_else(|| midi.display().to_string(), |n| n.to_string_lossy().into_owned());
    let bytes: u64 = s.tracks.iter().map(|t| t.bytes).sum();
    println!("{name}");
    println!(
        "  format {}, {}, {} tracks, {} of track data",
        s.format,
        tui::checks::describe_division(s.division),
        s.tracks.len(),
        fmt_bytes(bytes)
    );
    let total = s.notes();
    println!(
        "  {} notes, {} tempo change{}, {} to the last event at {rate} Hz",
        thousands(total),
        thousands(s.tempo.len() as u64),
        if s.tempo.len() == 1 { "" } else { "s" },
        audio_clock(secs[0])
    );
    println!("  read in {took:.2} s on {threads} thread{}", if threads == 1 { "" } else { "s" });
    println!();

    let kept_head = min_velocity
        .map(|v| format!("  {:>13}", format!("vel >= {v}")))
        .unwrap_or_default();
    println!(
        "  {:>5}  {:<5}  {:>13}{kept_head}  {:<7}  {:<14}  {:>9}  {:>9}  {:>9}  name",
        "track", "kind", "notes", "vel", "channels", "controls", "first", "last"
    );
    let dash = |show: bool, v: String| if show { v } else { "-".to_string() };
    for (i, t) in s.tracks.iter().enumerate() {
        let kind = match t.kind() {
            TrackKind::Notes => "notes",
            TrackKind::Setup => "setup",
            TrackKind::Empty => "empty",
        };
        let has_notes = t.first_note.is_some();
        let kept = min_velocity
            .map(|v| format!("  {:>13}", dash(has_notes, thousands(t.notes_from(v)))))
            .unwrap_or_default();
        let vel = t.velocity_range().map_or("-".to_string(), |(lo, hi)| {
            if lo == hi {
                lo.to_string()
            } else {
                format!("{lo}-{hi}")
            }
        });
        println!(
            "  {:>5}  {:<5}  {:>13}{kept}  {:<7}  {:<14}  {:>9}  {:>9}  {:>9}  {}",
            i + 1,
            kind,
            dash(has_notes, thousands(t.notes())),
            vel,
            channel_list(t.channels),
            dash(t.controls > 0, thousands(t.controls)),
            dash(has_notes, audio_clock(secs[1 + 2 * i])),
            dash(has_notes, audio_clock(secs[2 + 2 * i])),
            t.display_name().unwrap_or_default()
        );
    }
    println!();

    let count = |kind| s.of_kind(kind).count();
    let plural = |n: usize, what: &str| format!("{n} {what}{}", if n == 1 { "" } else { "s" });
    println!(
        "  {} with notes, {}, {}",
        plural(count(TrackKind::Notes), "track"),
        plural(count(TrackKind::Setup), "setup track"),
        plural(count(TrackKind::Empty), "empty track")
    );
    if let Some(b) = s.busiest() {
        let n = s.tracks[b].notes();
        println!(
            "  busiest: track {}, {} notes ({:.1}%)",
            b + 1,
            thousands(n),
            n as f64 * 100.0 / total as f64
        );
    }
    let tempo_tracks: Vec<String> = s
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, t)| t.tempos > 0)
        .map(|(i, _)| (i + 1).to_string())
        .collect();
    match tempo_tracks.len() {
        0 => println!("  no tempo changes: 120 bpm throughout"),
        1..=8 => println!("  tempo changes on track {}", tempo_tracks.join(", ")),
        n => println!("  tempo changes on {n} tracks"),
    }
    if let Some(v) = min_velocity {
        let kept: u64 = s.tracks.iter().map(|t| t.notes_from(v)).sum();
        let with = count(TrackKind::Notes);
        let left = s.tracks.iter().filter(|t| t.notes_from(v) > 0).count();
        println!(
            "  --min-velocity {v} keeps {} notes ({:.1}%) on {left} of {with} tracks; {} would render nothing",
            thousands(kept),
            if total > 0 { kept as f64 * 100.0 / total as f64 } else { 0.0 },
            plural(with - left, "track")
        );
    }
    Ok(())
}

/// Channels as ranges, 1-based: `1-16`, `1,3,10`.
fn channel_list(mask: u16) -> String {
    let mut out = Vec::new();
    let mut c = 0;
    while c < 16 {
        if mask & (1 << c) == 0 {
            c += 1;
            continue;
        }
        let start = c;
        while c < 16 && mask & (1 << c) != 0 {
            c += 1;
        }
        out.push(if c - start == 1 {
            format!("{}", start + 1)
        } else {
            format!("{}-{}", start + 1, c)
        });
    }
    if out.is_empty() {
        "-".into()
    } else {
        out.join(",")
    }
}

fn fmt_bytes(b: u64) -> String {
    const U: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = b as f64;
    let mut i = 0;
    while v >= 1024.0 && i + 1 < U.len() {
        v /= 1024.0;
        i += 1;
    }
    format!("{v:.2} {}", U[i])
}

/// Read the two soundfont-shaped figures `info` needs off the soundfont.
///
/// They were flags a caller had to supply, and there was no way to find the
/// right values short of rendering and dividing: layers is 2 for a stereo
/// library because a stereo sample becomes two hard-panned mono regions, 1 for
/// a compact mono bank, more for a layered one. Guessing low is the dangerous
/// direction -- it reports a file needing half the pool it does.
///
/// Layers is the median over a spread of keys and velocities rather than one
/// probe, because a library can be sparse at the extremes: a bottom octave
/// with no samples would read as 0 and a single velocity split as 1.
///
/// Release is a high percentile rather than the maximum. The estimate is about
/// how long the pool stays occupied, and one long region -- a pedal noise, a
/// release sample -- should not stand for the whole instrument.
fn derive_from_soundfont(sf: &std::path::Path, cfg: &Config) -> Result<(u32, f64, String)> {
    let bank = kestrel::load_bank(sf, cfg)?;
    let mut counts: Vec<usize> = Vec::new();
    let mut out = Vec::new();
    // The seed advances across probes so a library using `lorand`/`hirand`
    // is sampled across its random slices rather than being asked the same
    // question repeatedly. The median below then reflects what a real render
    // sees; a fixed seed would report one slice's layer count as the whole
    // instrument's.
    let mut seed = 0u64;
    for key in (21u8..=108).step_by(3) {
        for vel in [8u8, 32, 64, 96, 127] {
            out.clear();
            bank.note_on(0, key, vel, seed, cfg, 255, &mut out);
            seed += 1;
            if !out.is_empty() {
                counts.push(out.len());
            }
        }
    }
    counts.sort_unstable();
    let layers = counts.get(counts.len() / 2).copied().unwrap_or(1).max(1) as u32;

    let mut rel: Vec<f32> = bank.regions.iter().map(|r| r.release).collect();
    rel.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let release = if rel.is_empty() {
        1.0
    } else {
        rel[(rel.len() * 9 / 10).min(rel.len() - 1)] as f64
    };
    let name = sf
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| sf.display().to_string());
    Ok((layers, release, name))
}

fn info(
    path: PathBuf,
    block: u32,
    rate: u32,
    layers: u32,
    release: f64,
    soundfont: Option<PathBuf>,
) -> Result<()> {
    let cfg = Config::default();
    let (layers, release, derived) = match &soundfont {
        Some(sf) => {
            let (l, r, what) = derive_from_soundfont(sf, &cfg)?;
            (l, r, Some(what))
        }
        None => (layers, release, None),
    };
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "mid" || ext == "midi" || ext == "rmi" {
        let mut s = kestrel::midi::MidiStream::open(&path)?;
        println!("format {} division {:?}", s.format, s.division);
        println!("{} tracks", s.track_count);
        let wide = kestrel::midi::scan_extended_keys(&path).unwrap_or_default();
        if wide.template() {
            println!(
                "note keys over 127 and scale/octave tuning: written for the 31-EDO template; \
                 a render plays it as one without being told"
            );
        } else if wide.over_127 {
            println!(
                "note keys over 127 but no scale/octave tuning: not taken for the 31-EDO template; \
                 a render cuts its keys to seven bits, as BASSMIDI does (--31edo plays it as the template)"
            );
        }
        let mut counts = [0u64; 11];
        let mut cc_counts = [0u64; 128];
        let mut last_tick = 0u64;

        // Per-block density. This is the number that decides host memory: a
        // block is admitted as a whole, so every note-on inside it is held
        // until the block ends, whether or not the pool can take it.
        let mut clock = kestrel::midi::TempoClock::new(s.division, rate);
        // The other timing, only for the length: a file whose tempo map makes
        // the two differ says so (`--tempo-timing`).
        let mut exact = kestrel::midi::TempoClock::with_timing(s.division, rate, kestrel::midi::TempoTiming::Exact);
        let mut cur_block = 0u64;
        let mut in_block = 0u64;
        // One note-on count per block, kept so a sliding window over it can
        // estimate concurrency afterwards.
        let mut per_block: Vec<u64> = Vec::new();

        while let Some((tick, ev)) = s.next() {
            last_tick = tick;
            if let kestrel::midi::Event::Tempo(us) = ev {
                clock.set_tempo(tick, us);
                exact.set_tempo(tick, us);
            }
            let b = clock.frame_at(tick) as u64 / block as u64;
            if b != cur_block {
                while per_block.len() as u64 <= cur_block {
                    per_block.push(0);
                }
                per_block[cur_block as usize] = in_block;
                cur_block = b;
                in_block = 0;
            }
            if matches!(ev, kestrel::midi::Event::NoteOn { .. }) {
                in_block += 1;
            }

            let i = match ev {
                kestrel::midi::Event::NoteOn { .. } => 0,
                kestrel::midi::Event::NoteOff { .. } => 1,
                kestrel::midi::Event::Cc { num, .. } => {
                    cc_counts[num as usize & 127] += 1;
                    2
                }
                kestrel::midi::Event::Program { .. } => 3,
                kestrel::midi::Event::PitchBend { .. } => 4,
                kestrel::midi::Event::Tempo(_) => 5,
                kestrel::midi::Event::DrumPart { .. } | kestrel::midi::Event::ResetParts => 7,
                // A tuning message is an event for each pitch class of each
                // channel it names: counted once for each channel, at C.
                kestrel::midi::Event::Tune { pc: 0, .. } => 8,
                kestrel::midi::Event::Tune { .. } => 9,
                // A single-note change or bulk dump: an event for each key it sets.
                kestrel::midi::Event::KeyTune { .. } => 10,
                kestrel::midi::Event::Other => 6,
            };
            counts[i] += 1;
        }
        println!(
            "note-on {} note-off {} cc {} program {} bend {} tempo {} sysex {} other {}",
            counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[7],
            counts[6]
        );
        if counts[8] > 0 {
            println!("scale/octave tuning: {} channels retuned", counts[8]);
        }
        if counts[10] > 0 {
            println!(
                "single-note tuning: {} keys retuned, which BASSMIDI ignores and so does Kestrel",
                counts[10]
            );
        }
        if counts[2] > 0 {
            use kestrel::driver::{cc_role, CcRole};
            println!("controllers used:");
            let mut missing = 0u64;
            for (num, n) in cc_counts.iter().enumerate() {
                if *n == 0 {
                    continue;
                }
                let (name, role) = cc_role(num as u8);
                let note = match role {
                    CcRole::Applied => "applied".to_string(),
                    CcRole::Inert(why) => format!("inert: {why}"),
                    CcRole::Missing(why) => {
                        missing += *n;
                        format!("MISSING: {why}")
                    }
                };
                println!("  cc{:<4}{:<20}{:>10}  {}", num, name, n, note);
            }
            println!(
                "  {} of {} controller events ({:.1}%) are unimplemented",
                missing,
                counts[2],
                missing as f64 * 100.0 / counts[2] as f64
            );
        }
        while per_block.len() as u64 <= cur_block {
            per_block.push(0);
        }
        per_block[cur_block as usize] = in_block;
        println!("last tick {last_tick}");
        let (played, written) = (clock.frame_at(last_tick), exact.frame_at(last_tick));
        if played == written {
            println!("length {:.3} s", played / rate as f64);
        } else {
            println!(
                "length {:.3} s as BASSMIDI's player times it (the default); {:.3} s with --tempo-timing exact, \
                 the tempo map as written. The {} tempo changes fall between samples",
                played / rate as f64,
                written / rate as f64,
                counts[5]
            );
        }

        let (peak_block, peak_at) = per_block
            .iter()
            .enumerate()
            .map(|(i, &n)| (n, i as u64))
            .max()
            .unwrap_or((0, 0));

        // Concurrency, as note-ons inside one release window.
        //
        // Counting notes between their note-on and note-off measures nothing
        // here: black MIDI notes are a tick long, so that peaks in the low
        // hundreds on a file that genuinely needs millions of voices. What
        // keeps a voice alive is its release tail, and since the notes are far
        // shorter than the release, "note-ons in the last `release` seconds" is
        // the estimate that tracks the real pool.
        let win = ((release * rate as f64) / block as f64).ceil().max(1.0) as usize;
        let mut sum: u64 = per_block.iter().take(win).sum();
        let mut peak_win = sum;
        let mut peak_win_at = 0usize;
        for i in win..per_block.len() {
            sum += per_block[i];
            sum -= per_block[i - win];
            if sum > peak_win {
                peak_win = sum;
                peak_win_at = i + 1 - win;
            }
        }

        // 24 B per candidate layer plus 12 B per note-on is what the driver
        // holds for a block while it waits to admit it. See the development notes. The
        // process peak runs above this -- the spawn list, the backend's copy
        // and the per-track read buffers are all on top, and on the reference
        // file that came to about 1.35x -- so treat it as a floor.
        let per_note = 24 * layers as u64 + 12;
        let bytes = peak_block * per_note;
        println!();
        println!(
            "at --block {block}, {rate} Hz, --sf-layers {layers}, --sf-release {release:.2}s"
        );
        match &derived {
            Some(name) => println!("  the last two read from {name}"),
            None => println!("  the last two assumed; pass -s <soundfont> to read them off it"),
        }
        println!(
            "  busiest block  {:>14} note-ons, at {:.2}s",
            peak_block,
            peak_at as f64 * block as f64 / rate as f64
        );
        println!("  host memory    {:>14} for that block, at least", fmt_bytes(bytes));
        println!(
            "  peak {:.2}s span {:>14} voices, at {:.2}s -- roughly what a pool",
            release,
            peak_win * layers as u64,
            peak_win_at as f64 * block as f64 / rate as f64
        );
        println!("                                must hold for nothing to be stolen");

        // Two GiB for one block is where this stops being incidental.
        const COMFORTABLE: u64 = 2 << 30;
        if bytes > COMFORTABLE {
            let mut narrower = block;
            while narrower > 128 && peak_block * per_note / (block / narrower) as u64 > COMFORTABLE
            {
                narrower /= 2;
            }
            println!();
            println!("  That is a lot of host RAM for one block. Note-ons per block scale");
            println!("  with --block, so --block {narrower} would need about {},", 
                fmt_bytes(bytes / (block / narrower) as u64));
            println!("  and 128 is the floor. Lowering --max-voices does not help: the block");
            println!("  is held in full before admission thins it.");
        }
        return Ok(());
    }

    let bank = load_bank(&path, &cfg)?;
    println!("{}", bank.describe());
    for p in &bank.presets {
        println!(
            "  bank {:>3} program {:>3}  {:<24} {} regions",
            p.bank,
            p.program,
            p.name,
            p.regions.len()
        );
    }
    Ok(())
}

/// The note-slice pre-pass: one read of the MIDI, N streams out.
fn slice(midi: PathBuf, slices: u16, out: PathBuf) -> Result<()> {
    if slices < 2 {
        bail!(
            "--slices {slices} would not split anything; use 2 or more. \
             A file that renders whole should be rendered whole -- slicing \
             costs a pass of fixed overhead each and buys nothing back."
        );
    }
    let t0 = Instant::now();
    let size = std::fs::metadata(&midi).map(|m| m.len()).unwrap_or(0);
    log::info!(
        "slicing {} ({}) into {} streams under {}",
        midi.display(),
        fmt_bytes(size),
        slices,
        out.display()
    );

    let mut last = Instant::now();
    let sum = kestrel::slice::slice_file(&midi, &out, slices, |notes| {
        if last.elapsed().as_secs_f64() > 1.0 {
            let secs = t0.elapsed().as_secs_f64();
            log::info!(
                "{:>15} notes | {:.1} M notes/s",
                notes,
                notes as f64 / secs.max(1e-9) / 1e6
            );
            last = Instant::now();
        }
    })?;

    let wall = t0.elapsed().as_secs_f64();
    let written: u64 = sum.slices.iter().map(|s| s.bytes).sum();
    log::info!(
        "read {} events, {} notes in {:.2}s ({:.1} M notes/s)",
        sum.source_events,
        sum.source_notes,
        wall,
        sum.source_notes as f64 / wall.max(1e-9) / 1e6
    );
    if sum.strays > 0 {
        // Not a warning: files do this, and `GateTable` has always ignored
        // them. It is reported because a large count would mean the source
        // pairs its notes in some way the slicer has not anticipated, and
        // that *would* be a correctness problem.
        log::info!(
            "{} note-offs had nothing sounding and were dropped, as a whole render drops them",
            sum.strays
        );
    }

    // The evenness claim, checked rather than asserted. Striping within each
    // (channel, key) slot bounds the spread by the slot count, so anything
    // wider than a rounding error means the pairing state is wrong.
    let counts: Vec<u64> = sum.slices.iter().map(|s| s.header.notes).collect();
    let (lo, hi) = (
        counts.iter().copied().min().unwrap_or(0),
        counts.iter().copied().max().unwrap_or(0),
    );
    log::info!(
        "wrote {} ({} total), {} to {} notes a slice, spread {}",
        sum.slices.len(),
        fmt_bytes(written),
        lo,
        hi,
        hi - lo
    );
    log::info!("manifest: {}", sum.manifest.display());

    let first = sum
        .slices
        .first()
        .map(|s| s.path.display().to_string())
        .unwrap_or_default();
    log::info!(
        "render each with: kestrel --force-cli render --note-slice {first} -s <soundfont> \
         --backend merlin --merlin-promote-after 0 --limiter off --format float32 \
         -o <stem>.wav"
    );
    log::info!(
        "then sum them once: cargo run --release --example merge_stems -- -o mix.wav <stems>"
    );
    Ok(())
}

#[cfg(feature = "dev")]
fn null(a: PathBuf, b: PathBuf, threshold: f64) -> Result<()> {
    let wa = wav::read(&a)?;
    let wb = wav::read(&b)?;
    if wa.channels != wb.channels {
        bail!("channel count differs: {} vs {}", wa.channels, wb.channels);
    }
    let n = wa.interleaved.len().min(wb.interleaved.len());
    if wa.interleaved.len() != wb.interleaved.len() {
        log::warn!(
            "lengths differ: {} vs {} samples, comparing the first {}",
            wa.interleaved.len(),
            wb.interleaved.len(),
            n
        );
    }

    let mut peak_diff = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut peak_ref = 0.0f64;
    let mut worst = 0usize;
    for i in 0..n {
        let d = (wa.interleaved[i] - wb.interleaved[i]).abs() as f64;
        if d > peak_diff {
            peak_diff = d;
            worst = i;
        }
        sum_sq += d * d;
        peak_ref = peak_ref.max(wa.interleaved[i].abs() as f64);
    }
    let rms = (sum_sq / n.max(1) as f64).sqrt();
    let db = |v: f64| if v <= 0.0 { -f64::INFINITY } else { 20.0 * v.log10() };

    let identical = wa.interleaved[..n] == wb.interleaved[..n];
    println!("samples compared : {n}");
    println!("bit-identical    : {identical}");
    println!("reference peak   : {:.6} ({:.2} dBFS)", peak_ref, db(peak_ref));
    println!("peak difference  : {:.9} ({:.2} dB)", peak_diff, db(peak_diff));
    println!("rms difference   : {:.9} ({:.2} dB)", rms, db(rms));
    println!("worst sample     : {worst}");

    if db(peak_diff) > threshold {
        bail!(
            "null test failed: peak difference {:.2} dB is above the {:.2} dB threshold",
            db(peak_diff),
            threshold
        );
    }
    println!("PASS (below {threshold:.1} dB)");
    Ok(())
}

#[cfg(feature = "dev")]
fn gen_assets(dir: PathBuf, big_mb: Option<usize>, sustained: Option<usize>) -> Result<()> {
    std::fs::create_dir_all(&dir)?;
    testkit::simple_sf2(dir.join("simple.sf2"), 48000)?;
    testkit::rich_sf2(dir.join("rich.sf2"), 48000)?;
    testkit::single_note_midi(dir.join("single.mid"), 69, 127, 1.0)?;
    testkit::scatter_midi(dir.join("scatter1000.mid"), 1000, 10.0, 4, 36, 84)?;
    testkit::scatter_midi(dir.join("scatter100k.mid"), 100_000, 30.0, 16, 21, 108)?;
    testkit::simultaneous_midi(dir.join("stress2m.mid"), 2_000_000, 4.0)?;
    if let Some(mb) = big_mb {
        let p = dir.join(format!("big{mb}.sf2"));
        testkit::big_sf2(&p, 48000, mb)?;
        println!("wrote {} ({} MiB sample pool)", p.display(), mb);
    }
    if let Some(n) = sustained {
        let p = dir.join(format!("sustained{n}.mid"));
        testkit::sustained_midi(&p, n, 10.0)?;
        println!("wrote {} ({n} sustained notes)", p.display());
    }
    println!("wrote test assets to {}", dir.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{route, Cli, DevArgs, Route};
    use clap::Parser;
    use std::ffi::OsString;

    /// Only a dev build takes the developer options and commands; a release
    /// build, the downloadable zips, refuses them as unknown.
    #[test]
    fn developer_options_exist_only_in_a_dev_build() {
        let dev = cfg!(feature = "dev");
        for flag in [
            &["--no-sort"][..],
            &["--block-csv", "b.csv"],
            &["--gate-frames", "64"],
            &["--steal", "oldest"],
            &["--layers", "4"],
            &["--no-limiter"],
        ] {
            assert_eq!(render_args(flag).is_ok(), dev, "{flag:?}");
        }
        for kept in [&["--steal-percent", "50"][..], &["--note-grid"], &["--limiter", "off"]] {
            assert!(render_args(kept).is_ok(), "{kept:?}");
        }
        for cmd in [&["null", "a.wav", "b.wav"][..], &["gen-assets", "dir"]] {
            let argv = [&["kestrel", "--force-cli"][..], cmd].concat();
            assert_eq!(Cli::try_parse_from(argv).is_ok(), dev, "{cmd:?}");
        }
    }

    /// A wrong `--gpu-backend` is refused as it is parsed, naming the ones it
    /// could be, not after the soundfont has loaded.
    #[test]
    fn an_unknown_gpu_backend_is_refused_with_the_names() {
        let Err(e) = render_args(&["--gpu-backend", "5"]) else {
            panic!("--gpu-backend 5 parsed");
        };
        let e = e.to_string();
        assert!(e.contains("vulkan, dx12 or metal"), "{e}");
        let Err(e) = render_args(&["--gpu-backend", "gl"]) else {
            panic!("--gpu-backend gl parsed");
        };
        assert!(e.to_string().contains("OpenGL is no longer supported"), "{e}");
        assert!(render_args(&["--gpu-backend", "DX12"]).is_ok());
        assert!(render_args(&["--gpu-backend=vulkan"]).is_ok());
    }

    /// `--no-filter` is an option of every build since 1.5.0, a dev one until
    /// then, and stops the soundfont's filter only.
    #[test]
    fn no_filter_is_an_option_of_every_build() {
        let (off, _) = render_args(&["--no-filter"]).unwrap().to_config().unwrap();
        assert!(!off.font_filter && off.filter_enabled);
    }

    /// A release build renders with what a dev build's command line defaults
    /// to, so the same command writes the same file in either.
    #[test]
    fn a_release_build_renders_with_the_dev_defaults() {
        let args = render_args(&[]).unwrap();
        let (typed, _) = args.to_config().unwrap();
        let d = DevArgs::defaults();
        let (dt, ht) = (d.reduce_tile, d.gate_frames);
        assert_eq!((typed.reduce_tile, typed.gate_frames), (dt, ht));
        assert_eq!(typed.max_layers, d.layers);
        assert_eq!(typed.workgroup_size, d.workgroup);
        assert_eq!(typed.max_render_workgroups, d.render_workgroups);
        assert_eq!(typed.submit_voices, d.submit_voices);
        assert_eq!(typed.submit_voices, kestrel::config::Config::default().submit_voices);
        assert_eq!(typed.limiter_release_ms, d.limiter_release_ms);
        assert_eq!(typed.limiter_lookahead_ms, d.lookahead_ms);
        assert_eq!(typed.dc_blocker_hz, d.dc_blocker_hz);
        assert_eq!(typed.dc_blocker_hz, kestrel::config::Config::default().dc_blocker_hz);
        assert!(typed.dc_blocker && !kestrel::config::Config::default().dc_blocker, "on for a render, off for the library");
        assert!(typed.lfo_enabled && typed.mod_env_enabled && typed.sort_voices);
        assert!(typed.filter_enabled && typed.font_filter && typed.gain_ramp && typed.filter_ramp);
        assert!(typed.limiter && typed.limiter_true_peak && !typed.unchecked_shaders);
        assert_eq!(format!("{:?}", typed.steal_rule), "Quietest");
        assert_eq!(format!("{:?}", typed.admit_rule), "Loudest");
    }

    #[test]
    fn analytic_options_validate_only_applicable_controls() {
        let (cfg, _) = render_args(&["--phase-mode", "analytic", "--phase-seed", "42",
            "--phase-pool", "8", "--phase-preserve-attack-ms", "5"])
            .unwrap().to_config().unwrap();
        assert!(cfg.phase.active());
        assert_eq!(cfg.phase.seed, 42);
        assert_eq!(cfg.phase.pool_size, 8);
        assert_eq!(cfg.phase.preserve_attack_ms, 5.0);
        for flags in [
            &["--phase-mode", "analytic", "--phase-strength", "NaN"][..],
            &["--phase-mode", "analytic", "--phase-pool", "0"][..],
        ] { assert!(render_args(flags).unwrap().to_config().is_err()); }
        assert!(render_args(&["--phase-mode", "analytic", "--phase-continuous", "--phase-pool", "0"])
            .unwrap().to_config().is_ok());
        assert!(render_args(&["--phase-mode", "baseline", "--phase-strength", "NaN", "--phase-pool", "0"])
            .unwrap().to_config().is_ok());
    }

    fn r(args: &[&str]) -> Route {
        route(&args.iter().map(OsString::from).collect::<Vec<_>>())
    }

    /// A bare launch gets the guided renderer; the command line is behind
    /// `--force-cli` wherever it sits; and help is never refused, because it
    /// is how `--force-cli` gets found.
    #[test]
    fn a_command_line_goes_to_the_front_end_it_asked_for() {
        assert_eq!(r(&[]), Route::Guided);
        assert_eq!(r(&["--extras-window"]), Route::Extras(None));
        assert_eq!(r(&["--extras-window", "--parent", "4242"]), Route::Extras(Some(4242)));
        // A parent that is not a process id is not a route to Extras.
        assert_eq!(r(&["--extras-window", "--parent", "me"]), Route::Notice);
        assert_eq!(r(&["--extras-window", "--parent"]), Route::Notice);
        assert_eq!(r(&["--merlin-window"]), Route::Merlin);
        // What the windows are opened with is what the route answers to: a
        // flag that drifted from its route would open a window that says "use
        // --force-cli".
        let args = |v: Vec<String>| v.iter().map(OsString::from).collect::<Vec<_>>();
        assert_eq!(super::route(&args(super::tui::extras::window_args(77))), Route::Extras(Some(77)));
        assert_eq!(super::route(&args(super::tui::merlin::window_args())), Route::Merlin);
        assert_eq!(r(&["--merlin-window", "render"]), Route::Notice);
        assert_eq!(r(&["render", "a.mid", "-s", "f.sf2", "-o", "a.wav"]), Route::Notice);
        assert_eq!(r(&["gpu-info"]), Route::Notice);
        assert_eq!(r(&["--force-cli", "render", "a.mid"]), Route::Cli);
        assert_eq!(r(&["render", "a.mid", "--force-cli"]), Route::Cli);
        assert_eq!(r(&["--help"]), Route::Cli);
        assert_eq!(r(&["-V"]), Route::Cli);
        assert_eq!(r(&["help", "render"]), Route::Cli);
        // The Extras flag is honoured only on its own.
        assert_eq!(r(&["--extras-window", "render"]), Route::Notice);
    }

    /// Declared to clap, so it parses on either side of the subcommand rather
    /// than reaching one as an unknown argument.
    #[test]
    fn force_cli_parses_before_or_after_the_subcommand() {
        use clap::Parser;
        for argv in [
            ["kestrel", "--force-cli", "gpu-info"],
            ["kestrel", "gpu-info", "--force-cli"],
        ] {
            assert!(super::Cli::try_parse_from(argv).is_ok(), "{argv:?}");
        }
    }

    fn render_args(extra: &[&str]) -> Result<super::RenderArgs, clap::Error> {
        use clap::Parser;
        let mut argv = vec!["kestrel", "render", "a.mid", "-s", "f.sf2", "-o", "a.wav"];
        argv.extend_from_slice(extra);
        match super::Cli::try_parse_from(argv)?.cmd {
            super::Cmd::Render(args) => Ok(args),
            _ => unreachable!("the argument list names the render subcommand"),
        }
    }

    /// `--backend merlin` is the per-key render on the device, from merlin's own
    /// parser, with the filters on a 400-cent grid: no flag asks for it, and no
    /// other backend gets it. The older time-major render, and exact filters,
    /// are what a dev build can still ask for.
    #[test]
    fn backend_merlin_is_the_per_key_render() {
        let cfg = |extra: &[&str]| render_args(extra).unwrap().to_config().unwrap().0;
        let m = cfg(&["--backend", "merlin"]);
        assert!(m.merlin_key_major && m.merlin_key_major_gpu && m.merlin_key_parse);
        assert_eq!(m.merlin_filter_cents, 400.0);
        assert!(m.merlin_km_warp, "a bend is followed by default");
        assert!(m.merlin_km_gain, "a channel gain is followed by default");
        assert!(m.merlin_km_lfo, "the channel LFOs are followed by default");
        assert!(m.merlin_km_filter, "CC74 under a sounding note is followed by default");
        assert!(m.merlin_km_porta, "portamento is followed by default");
        assert!(m.merlin_km_release, "CC72 under a sounding note is followed by default");
        assert!(m.merlin_km_envelope, "CC73 and CC75 under a sounding note are followed by default");
        assert!(m.merlin_km_early_release, "a note let go mid-attack is released exactly by default");
        for other in ["gpu", "cpu"] {
            let o = cfg(&["--backend", other]);
            assert!(!o.merlin_key_major && !o.merlin_key_major_gpu && !o.merlin_key_parse && !o.merlin_km_warp && !o.merlin_km_gain, "{other}");
            assert_eq!(o.merlin_filter_cents, 0.0, "{other}");
        }
        #[cfg(feature = "dev")]
        {
            let t = cfg(&["--backend", "merlin", "--merlin-time-major"]);
            assert!(!t.merlin_key_major && !t.merlin_key_major_gpu && !t.merlin_key_parse && !t.merlin_km_warp);
            assert_eq!(t.merlin_filter_cents, 0.0);
            assert!(!cfg(&["--backend", "merlin", "--merlin-no-warp"]).merlin_km_warp);
            assert!(!cfg(&["--backend", "merlin", "--merlin-no-gain-curves"]).merlin_km_gain);
            assert!(!cfg(&["--backend", "merlin", "--merlin-no-lfo"]).merlin_km_lfo);
            assert!(!cfg(&["--backend", "merlin", "--merlin-no-filter-follow"]).merlin_km_filter);
            assert!(!cfg(&["--backend", "merlin", "--merlin-no-portamento"]).merlin_km_porta);
            assert!(!cfg(&["--backend", "merlin", "--merlin-no-release-follow"]).merlin_km_release);
            assert!(!cfg(&["--backend", "merlin", "--merlin-no-envelope-follow"]).merlin_km_envelope);
            assert!(!cfg(&["--backend", "merlin", "--merlin-no-early-release"]).merlin_km_early_release);
            assert_eq!(cfg(&["--backend", "merlin", "--merlin-filter-cents", "0"]).merlin_filter_cents, 0.0);
        }
        // The three flags that used to ask for it are gone.
        for gone in ["--merlin-key-major", "--merlin-km-gpu", "--merlin-key-parse"] {
            assert!(render_args(&["--backend", "merlin", gone]).is_err(), "{gone}");
        }
    }

    /// A render saves its progress unless it is a merlin one, which cannot be
    /// resumed and would only warn about it every time.
    #[test]
    fn a_merlin_render_asks_for_no_checkpoint_and_the_others_do() {
        let checkpoint = |backend: &str| {
            let args = render_args(&["--backend", backend]).unwrap();
            let mut job = args.to_job().unwrap();
            args.with_checkpoints(&mut job, ["kestrel", "render"]);
            job.checkpoint.is_some()
        };
        assert!(!checkpoint("merlin"));
        assert!(checkpoint("gpu") && checkpoint("cpu"));
    }

    /// `--merge` belongs to `--tracks`, and a stem format means nothing to it.
    /// `--stem-format` has a default, which must not count as naming it.
    #[test]
    fn merge_goes_with_tracks_and_not_with_a_stem_format() {
        let merged = |extra: &[&str]| render_args(extra).map(|a| a.to_job().unwrap().stems.map(|s| s.merge));
        assert_eq!(merged(&["--tracks", "all", "--merge"]).unwrap(), Some(true));
        assert_eq!(merged(&["--tracks", "all"]).unwrap(), Some(false));
        assert!(render_args(&["--merge"]).is_err(), "--merge without --tracks");
        assert!(render_args(&["--tracks", "all", "--merge", "--stem-format", "flac"]).is_err());
        // `--tracks` conflicts with `--track`, and clap waives a requirement
        // on an argument that conflicts with one present, so these three
        // need their own conflict with `--track` or they are ignored.
        assert!(render_args(&["--track", "2", "--merge"]).is_err());
        assert!(render_args(&["--track", "2", "--stem-format", "flac"]).is_err());
        assert!(render_args(&["--track", "2", "--track-jobs", "3"]).is_err());
        assert!(render_args(&["--track", "2"]).is_ok());
    }

    /// `--volume` is a percentage from 0 to 200, and 100 is exactly unity, so a
    /// render that never names it is the render it was before. `-15` was
    /// refused as an unknown `-1` until 2026-09-14; it is still refused, but
    /// the message says what it would be as decibels.
    #[test]
    fn volume_is_a_percentage_up_to_200() {
        let gain = |extra: &[&str]| {
            render_args(extra).map(|a| a.to_config().unwrap().0.master_volume)
        };
        assert_eq!(gain(&[]).unwrap(), 1.0);
        assert_eq!(gain(&["--volume", "50"]).unwrap(), 0.5);
        assert_eq!(gain(&["--volume", "200"]).unwrap(), 2.0);
        assert_eq!(gain(&["--volume", "0"]).unwrap(), 0.0);
        assert_eq!(gain(&["--volume=17.5%"]).unwrap(), 0.175);
        assert!(gain(&["--volume", "201"]).is_err());
        let err = render_args(&["--volume", "-15"])
            .err()
            .expect("-15 is refused")
            .to_string();
        assert!(err.contains("--volume 17.8"), "{err}");
    }

    /// The ceiling's own help describes negative values, and clap refused them
    /// with a space until 2026-09-14.
    #[test]
    fn a_negative_ceiling_parses_with_a_space() {
        assert_eq!(render_args(&["--ceiling-db", "-1"]).unwrap().ceiling_db, Some(-1.0));
    }

    /// `--dc-blocker` went when the filter became part of every render (2026-12-23), so
    /// a dev build's `--no-dc-blocker` is the only flag about it that turns anything.
    #[test]
    fn the_dc_blocker_is_on_with_no_flag_for_it() {
        assert!(render_args(&["--dc-blocker"]).is_err());
        assert!(render_args(&["--limiter", "off"]).unwrap().to_config().unwrap().0.dc_blocker);
        #[cfg(feature = "dev")]
        assert!(!render_args(&["--no-dc-blocker"]).unwrap().to_config().unwrap().0.dc_blocker);
        #[cfg(not(feature = "dev"))]
        assert!(render_args(&["--no-dc-blocker"]).is_err());
    }

    /// `--edo`, `--scala`, `--kbm` and `--tuning-ref` were retired before 1.3.0 shipped
    /// (the user, 2026-10-06: only 31-EDO template files are played, and that is
    /// `--31edo`). They are not flags, and nothing on the command line lays a tuning over
    /// every key, and so does no flag for single-note tuning messages (`--mts-notes`, retired
    /// the same day); `--31edo` is what is left.
    #[test]
    fn the_retired_tuning_flags_are_not_flags_and_the_others_still_are() {
        for gone in [
            &["--edo", "31"][..],
            &["--scala", "x.scl"],
            &["--kbm", "x.kbm"],
            &["--tuning-ref", "69:432"],
            &["--mts-notes"],
        ] {
            assert!(render_args(gone).is_err(), "{gone:?} should be refused");
        }
        let (cfg, _) = render_args(&["--31edo"]).unwrap().to_config().unwrap();
        assert!(cfg.edo31 && !cfg.mts_notes);
        assert!(cfg.tuning.is_none(), "no flag sets a tuning over every key");
        assert!(render_args(&[]).unwrap().to_config().unwrap().0.tuning.is_none());
    }
}
