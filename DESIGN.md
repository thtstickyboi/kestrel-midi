# How Kestrel works

The [README](README.md) says how to use Kestrel. This is how it works inside, and the measurements behind its choices.

- [The render loop](#the-render-loop)
- [Per-track rendering](#per-track-rendering)
- [Stopping and resuming](#stopping-and-resuming)
- [Tuning](#tuning)
- [Memory](#memory)
- [Sizing a job with `info`](#sizing-a-job-with-info)
- [Admission and voice stealing](#admission-and-voice-stealing)
- [Realtime playback simulation](#realtime-playback-simulation)
- [Limiting](#limiting)
- [Merlin](#merlin)
- [Matching BASSMIDI](#matching-bassmidi)

## The render loop

One command buffer per audio block, five compute passes: **steal**, **spawn**, **render**, **reduce**, **compact**. The host parses MIDI and resolves presets, which is branchy table-lookup work that stays on the CPU permanently; the device does everything per-voice and per-sample. The host builds the next block while the device renders the current one, rather than waiting for it, and builds a block's admitted voices on several CPU cores.

**Renders are byte-identical.** Two runs of the same file with the same settings produce bitwise identical output. Nothing in the render path uses a floating-point atomic, because float atomics are non-deterministic in ordering: the mixdown is a fixed-order tree reduction into per-workgroup partial buffers no other workgroup touches, voice slots are assigned by index rather than from an atomic counter, and the pool sort is a stable radix sort. The only atomics in the codebase are integer histogram bins. Work spread over CPU threads writes each result to its own place, so the thread count never changes the output. (An encoded file is byte-identical for the same ffmpeg build; a different ffmpeg version may encode the same audio differently.)

**Phase is 32.32 fixed point**, not float. f32 loses fractional resolution past 2^24 samples, audible as detuning on long samples, and f64 costs real throughput on consumer NVIDIA parts. WGSL has no portable u64, so the device holds it as two u32 lanes.

**The voice pool is structure-of-arrays** inside a single storage buffer: field `f` of voice `i` at `f * capacity + i`. It is re-sorted by sample region every block during compaction so neighbouring invocations hit the same cache lines. That sort is what keeps the sample fetches cheap: measured through a whole render, the GPU's memory controller sits around 3% busy, so the time goes to compute and to keeping the device fed, not to memory bandwidth.

**Note-offs do not search the pool.** The pool is reordered every block, so a voice cannot be found by index. The lookup is inverted: the host publishes, per (channel, key), how many note-offs it has seen and on which frames, as runs of the same frame, and each voice finds its own release frame by binary search over them. However many note-offs a block carries, the table stays within about 67 MB at the defaults.

**A block where nothing sounds and nothing starts never reaches the device.** Its zeros are written on the host, and the limiter still runs over them, so the output is the same bytes.

**One submission is one piece of work to Windows' watchdog, which resets a graphics driver at 2 seconds,** and a block of millions of voices on a slow card can take that long. A block that covers more than the submission budget (4,194,304 voices by default, over three times the default pool, so a render at stock settings never splits; a dev build has `--submit-voices`) therefore goes up as several submissions: the render pass is cut by workgroup range, the steal and spawn go with the first part and the reduce and compact with the last. Where it is cut changes no output bit, since each render workgroup writes only its own partials and the reduce reads them in a fixed order. The budget moves with the machine: it halves when the host waited over 0.4 s for a part, and doubles back after sixteen quiet blocks. A block that does not split runs the shader it always did (the workgroup base is compiled in as a constant, and the pipelines that read it are built the first time a block splits). A render that has to split pays about 6 ms a boundary, 1.7% on a 44.7M-note file at a 6M-voice cap.

## Per-track rendering

**Up to 256 tracks share one GPU dispatch.** Each track is a lane with its own region of every buffer, and the ordinary shaders are rewritten as the pipelines are built so each access adds its lane's base. Nothing a lane computes depends on the others, so a stem is byte for byte its track rendered alone. The sample pool and the read-only tables are shared. The host work for the lanes runs on `--track-jobs` threads while the batch is on the device. A thin track costs a lane a few milliseconds per sounding block whatever its voice count, so batching is what makes thousands of thin tracks fast.

**A merge is summed exactly**, in 128-bit fixed point in units of 2^-96, which holds every f32 from 2^-73 to 2^30 without rounding. So the merged file is the same bytes in any order the tracks finish in, and a one-track file merges to exactly the file a normal render writes.

**Each track holds its own voices and candidates.** The voice total is split evenly. Every lane's pool is a region of one buffer, and an adapter binds only so much of one buffer, so the more tracks share the device at once, the fewer voices each can hold; past that the render runs fewer tracks at a time rather than refusing. Each track's admission list is capped at 64 candidates per pool slot, between 2^16 and 2^19, where a normal render allows 2^27: with 256 tracks in flight at the full cap, the largest file tested held 25 GB of host memory three minutes in, and about 2 GB with the per-track cap.

**The reduce gives a thin lane one thread a sample.** The mixdown reduce gave every output sample its own 64-thread workgroup, which is 2.1 million workgroups a batch at 256 lanes however few partials a lane has. A block with at most 64 render workgroups now reduces one sample per thread, building the same tree in registers in the same order, so the bytes are the same. A normal render keeps the workgroup-per-sample pass, which is 0.3% of its device time and reads strided where the thread-per-sample version would not. A per-track render of 137 stems ran 11% faster (174.5 s to 154.7 s) and the reduce 58 times faster per batch. Writing it turned up a real difference the renders could not: a single `-0.0` partial came out `-0.0` from the new pass and `+0.0` from the old, because the compiler folds a constant zero added to a value and keeps no sign, so the zero it adds is written by the host where nothing can fold it. A kernel test runs both passes on random partials, every count from 1 to 64.

**Progress** is 0.55 of the notes read plus 0.45 of the blocks rendered inside each track's notes. Every block of every track would count the silent ones, which cost almost nothing; notes alone run ahead early, because the busiest tracks render first, and note spans alone run behind. On two community merges the projected end was off by up to 23% and 22% after the first fifth of the render, where counting blocks was off by up to 209% and 150%.

## Stopping and resuming

A resumed render writes the bytes an uninterrupted one does, so a checkpoint has to hold every piece of state that carries from one block to the next, and anything it leaves out has to be rebuilt to the same value.

**The state is taken at a held block boundary, not drained.** The host prepares block k+1 while block k is on the device, so between two blocks the driver holds a half-built one. When a checkpoint is due, the driver is asked after a block is submitted to skip preparing the next, saves, and prepares that one block afterwards with the device idle for that long. A fresh driver is in the same state as a held one, so a resume needs no special first block. The preparation reads nothing the device wrote, so holding changes no sample, and that is tested apart from saving.

**What is saved is where the render is, not the pool.** The MIDI reader's position and tempo clock, every channel's controllers, the gate table, the output stage's limiter and filter state, the counters, and the live voices. Compaction packs the live voices to the front of the pool and a slot past the live count is written before it is read, so only that prefix goes to disk: 38 MiB at the 68-second mark of a 131-second render of a 44.7M-note file, against about 4 GiB for the whole pool at the largest. Each struct is saved by destructuring it exhaustively, so a field added later does not compile until it is either saved or named as rebuilt, and each piece of state was dropped from loading in turn to check that a test notices. A controller's sound variants are rebuilt from the raw controller values they were made from, not from the quantised keys the driver looks them up by.

**The audio** is written to `name.partial.wav` and renamed when whole. The checkpoint holds its length and a hash of its last mebibyte, and a resume cuts the file back to that, which is what makes audio written after the last checkpoint not appear twice. An encoder cannot be cut and continued, so the samples fed to it are kept in `<file>.krsm.pcm` and a new encoder is fed them again.

**A per-track render saves its mix as an exact integer sum,** which is why a track's blocks go in once and in any order. A track that was under way has already added part of itself to the mix, so the checkpoint also records how many of each unfinished track's blocks are in it, and a resumed track renders from its start but leaves those out. The mix and the counts are read at one instant, under a lock that a block going in holds for reading and a checkpoint for writing.

**A checkpoint is a `.krsm` file** written to a temporary name, synced and renamed, ending in a hash of everything before it, so one cut off by a crash is detected and refused. It is refused too if anything the render depended on has changed, and the build of Kestrel is part of that, matched exactly: a rebuild of the same source counts, since the engine can differ within one version. It costs a stock render little: whole-file renders of a 44.7M-note file alternated against the build without it were 0.5% slower over five rounds and 0.14% over the three taken on a quiet machine, inside the run-to-run spread.

## Tuning

**Pitch is worked out on the host,** so tuning needs no shader. A voice's phase step is computed from its note's cents when the note is built, and the device only ever sees the step. A MIDI Tuning Standard scale/octave message adds cents by pitch class to the channels in its mask, from the next note-on, and leaves the key, and so the sample, alone, as BASSMIDI does; a GM System On or GS Reset takes it away.

**The 31-EDO template** is a player's convention: a file carries note keys 0 to 255, one step of 31 each, which is not MIDI, and the player turns each into an ordinary key on one of three adjacent channels, tuned a few tens of cents apart by three scale/octave messages. Kestrel is the player and the synth at once, so it remaps notes, mirrors controllers over the three channels and applies the three messages itself. Pitches measure within 0.012 cents of true 31-EDO, the 14-bit messages' own resolution.

**A template file is recognised by a note key over 127,** which no other file has, so a render turns the template on by itself, without being told. That check reads the start of each track (128 KiB of each of the first 1,024 tracks, a fraction of a second), so `--31edo` is there to force it for a template file whose first such key comes later, or that has none. Each job of a batch is its own render and would be recognised per file; a batch still refuses such a file, since the option used to be one flag for the whole batch.

**A render of a file that uses none of it** pays a test on a note-on and a test on an event: the reference renders hash the same, and whole-file renders alternated against the build before it differ by about 0.1 s of 78.

## Memory

Kestrel requests whatever limits your adapter reports and checks them before allocating. If the render pass needs more workgroup storage than your card offers, or `--max-voices` implies a pool larger than your card will bind, it stops and names the flag to lower. It does not degrade quietly.

**VRAM is usually the binding constraint.** The startup line prints the breakdown:

```
gpu: NVIDIA GeForce RTX 5060 Laptop GPU (Vulkan) | 1148.6 MiB of device buffers
(757.1 MiB sample pool, 250.0 MiB voice pool for 1310720 voices, 64.0 MiB partials)
```

Three things allocate: the **voice pool**, sized by `--max-voices` and scaling linearly (250 MiB at the 1,048,576 default); the **partial buffers** used by the mixdown, 64 MiB at the defaults; and the **sample pool**, your soundfont resampled to one rate, which for a large multi-sampled piano runs to hundreds of megabytes.

**The sample pool can be bigger than one buffer.** wgpu gives a shader at most 2,047 MiB of any one buffer, on every backend, and DX12 will not make a bigger buffer at all. So from 1.2.3 a pool past that is split across up to four buffers of one binding each, which is 8 GiB less a few bytes. That is also where a sample's 32-bit start index runs out. Every sample read in the render pass goes through one function, which picks the buffer by the word's index, and linear interpolation reads its two words in a single branch so the two loads still go out together. A pool that fits one buffer compiles exactly the shader it always did, byte for byte. A split one renders about 4% slower on a full-length file. Samples may straddle a boundary: each word is looked up on its own.

**An SF2 is downsampled to fit `--pool-budget`.** If its samples come to more, Kestrel halves the pool's sample rate until they fit, on the grounds that a downsampled render beats no render. From 1.2.3 the budget is sized from the GPU when it is not given: three quarters of the card's total video memory, never below the old 2 GB and never above what four buffers hold. It uses the total rather than what is free, because free memory moves with other programs, and a soundfont near the edge would then load at two rates on two runs. The same command therefore gives the same file on one machine, but can give a different one on a card with less memory. An SFZ is never downsampled; a pool the card cannot hold stops with a message naming its size.

The voice pool is one storage buffer, and every adapter caps how much of a single buffer a shader may bind. That is the ceiling on `--max-voices`: **16,519,104** on an RTX 5060 at the default `--steal-percent`, 8,259,552 on an Intel RaptorLake-S iGPU. `kestrel --force-cli gpu-info` prints the figure for *your* card. From 1.3.0 the guided renderer offers the lower of that and what the card's memory holds with your soundfont loaded, and says which; a count over the memory's is taken with a warning, since a driver may spill it into system memory, slowly. The memory figure is read from DXGI on Windows and from `nvidia-smi` or sysfs on Linux, and a Mac has none. The cap is on the pool, not on the piece -- a file with more simultaneous notes than the pool holds still renders, with the excess stolen and dropped.

**Host RAM** is mostly the soundfont -- Kestrel keeps its own copy of the sample pool -- plus the note-ons of the block being admitted. Admission cannot choose until a block's last note-on is in, so the note-ons inside one block are held until it ends, and that scales with `--block`. It is capped: past **134,217,728 candidates** in one block (about 4.5 GiB) the block is thinned evenly across its length rather than held whole, so even a block carrying billions of note-ons fits in memory. A per-track render caps each track far lower, at 64 candidates per voice slot. Thinning keeps or drops whole note-ons: until 1.2.1 it went layer by layer, and because a stereo sample loads as a left layer then a right one, it kept every left half and the mix went hard left in the densest moments. Below the cap nothing is thinned. If a render still dies on a failed allocation rather than a GPU error, lower `--block` (128 is the floor). Lowering `--max-voices` does *not* help, because the block is considered in full before admission thins it.

## Sizing a job with `info`

`kestrel info` is the first thing to reach for when a render sounds wrong: it tells you what Kestrel *thinks* your file contains, which is often not what you think it contains. On a MIDI it also sizes the job before you start it:

```bash
kestrel --force-cli info huge.mid --block 512 --sf-layers 2 --sf-release 1.5
```

```
at --block 512, 48000 Hz, --sf-layers 2, --sf-release 1.50s
  the last two assumed; pass -s <soundfont> to read them off it
  busiest block        94289755 note-ons, at 286.66s
  host memory          5.27 GiB for that block, at least
  peak 1.50s span      386892142 voices, at 285.30s -- roughly what a pool
                                must hold for nothing to be stolen
```

| what `info` says | what to do |
|---|---|
| peak span under `--max-voices` | nothing. The defaults will not drop or steal a single voice |
| peak span above it | raise `--max-voices` towards it, up to the ceiling `gpu-info` prints |
| host memory in the gigabytes | lower `--block`. Not `--max-voices` -- that does not help |

Pass `-s <soundfont>` and `info` reads `--sf-layers` and `--sf-release` off it rather than taking them on trust. For anything that is not black MIDI the first row is the answer and there is nothing to tune. The host memory row does not yet know about the per-block candidate cap under *Memory*, so for a block past it the real figure is lower than the one printed.

## Admission and voice stealing

Stealing decides who dies. **Admission decides who never starts**, and on a saturated file that is the bigger number by an order of magnitude -- on a 44.7M-note file against a 32,767-voice pool, 83.7M note-ons were dropped against 5.7M voices stolen.

How much of that you face is a function of pool size, and the pool can be far larger than the default. On that same file, against a 22,528-region piano, measured at 1.1.0:

| `--max-voices` | dropped | stolen | realtime |
|---|---|---|---|
| 1,048,576 (default) | 12,077,835 | 49,667,330 | 1.79x |
| 4,194,304 | 511,768 | 33,624,100 | 0.94x |
| 13,421,568 | **0** | **0** | 0.88x |

At its busiest the file has 5,338,314 voices sounding at once. With 13,421,568 slots every note sounds, none refused and none cut short, for 4.3 GiB of device buffers. Admission stops mattering well before stealing does, and past what the file needs a bigger pool costs memory rather than time: 16,519,104 voices renders in the same 148 s.

**Admission** ranks an oversubscribed block by opening amplitude and keeps the loudest. Thinning the block evenly instead, which a dev build offers as `--admit even` for comparison, measurably loses at small pools -- at 32,767 voices, -10.065 dB RMS against `even`'s -11.225 at an identical peak, which is what "the long loud notes survived" looks like as a number -- and the gap narrows as the pool grows, to within 0.01 dB at the default. There is no duration term: ranking is purely by opening amplitude, so a loud note cut short and a loud note held look the same.

**Stealing** kills the voices with the lowest envelope level, ties broken by note id. Killing the earliest-started instead sounds backwards under saturation and is: the oldest voices are the mature, sounding ones. (A dev build keeps `--steal oldest` and `drop-new`, which refuses the incoming note, for comparison.)

**Duplicate notes are coalesced** (`--coalesce`, on by default since 1.4.0). Layered tracks write the same note many times: same channel, key, velocity, tick and release. Those would build identical voices, so a look-ahead over the file turns them into one voice at the summed gain. Since 1.5.0 copies that are let go at different times share one too, where the region holds full level until its release: the voice counts how many copies are still held, and every copy let go falls at the same rate. That is close rather than exact, -113 dB peak or better against the unmerged render on two stretches of real files. The look-ahead is bounded by memory, 512 MiB, not by a count of notes. It sounds the same to within float rounding (`N * g` is not the same float as `g + ... + g`), and a dense file keeps more of its notes, because far fewer voices are stolen or dropped. Coalescing is deterministic, but its output is not the bytes of an uncoalesced render, which is why `--coalesce off` exists.

**`--steal-percent`** (25) caps how much of the pool one block may replace. Unbounded, a block whose note-ons outnumber the pool replaces *every* voice, so no voice outlives the block it was born in and a saturated passage renders as a stream of 85 ms attack fragments instead of notes.

## Realtime playback simulation

`--rts` gives an offline render the timing of a player that looks at the MIDI once a video frame. The player is a sequence of frame boundaries, and an event is delivered at the first one at or after its own time, so events are late by up to a frame and never early. Order within a frame is the file's.

Boundary `i` is `(i + offset(i)) * gap`, where the offset wobbles slowly inside `--rts-tol` and comes from a hash of the frame's number and `--rts-seed`. Nothing accumulates, so a boundary can be worked out without the ones before it: two renders are the same bytes, a checkpoint has nothing to save for it, and a track rendered alone uses the whole file's frames. The frame lengths are a model of a player, not a recording of one.

At 60 Hz between 60% and 95% of the notes in the files tested start and end inside one frame, and so on one sample. BASSMIDI plays such a note through the first 4 ms step of its attack and lets it go, unless its release is over within a step, so `--rts` does too, on the 4 ms grid of `--note-grid`.

## Limiting

Black MIDI mixes clip constantly -- a saturated section can peak at hundreds of times full scale -- so what happens at the ceiling matters more than usual.

**`balanced`** (default since 1.4.0) puts a leveler in front of the brickwall and takes the mix in 2.5 dB lower. Sustained loud passages are levelled before the brickwall sees them, so the peaks are not pinned at the ceiling: it lands about at omni's level and 3 dB under the brickwall's, without omni's drag after a loud burst. The brickwall still runs behind it, so the output is bounded as in every mode.

**`brickwall`** is a lookahead true-peak limiter. It sees peaks before they arrive and cannot exceed its ceiling, so nothing downstream ever has to hard-clip. `--ceiling-db` sets the ceiling. Its 2 ms lookahead is also the render latency, which for an offline renderer costs nothing. Since 1.4.0 it also holds: the gain stays where a peak put it until a whole 20 ms has passed without the requirement reaching it. Before, on a steady low note the gain dipped at each peak and recovered between them, modulating the note once a half-cycle, which measured -31 dB total harmonic distortion at 30 Hz and -38 dB at 55 Hz on a +6 dBFS sine. With the hold the gain does not move on a steady note, and the distortion is at the float32 floor, -153 dB, at all four frequencies tested.

**`omni`** is a port of the realtime limiter OmniConverter ships, originally from Kiva. It is a feedback follower: it sees a peak only once the peak has passed, which is why it needs a third of a second of release, and that release audibly drags the level down after every loud moment. It does not bound its own output, so since 1.1.0 the brickwall runs behind it as a safety stage at the render's ceiling: wherever omni stays under the ceiling the output is omni's, delayed by the lookahead, and nothing clips.

**`off`** disables limiting. Your mix will clip. Refused for encoded output.

Every block leaves through one output stage, in this order: `--volume` above 100%, the DC blocker, the limiter, `--volume` at or below 100%, then a final clamp. A per-track merge runs it once, on the summed mix.

**`--volume`** at or below 100 scales the limited output, so 50 is exactly half the 100% file, sample for sample. Above 100 the extra goes in ahead of the limiter, which holds the ceiling. Until 1.2.1 it scaled every voice instead, so all of it went in ahead of the limiter. A dense mix sits far above full scale, so halving it still hit the ceiling: it eased the compression rather than lowering the file.

**The DC blocker**, part of every render since 1.5.0 and a flag before that, is a second-order Butterworth high-pass at 15 Hz ahead of the limiter. A very high voice count builds a pedestal: the near-DC part of each voice adds coherently, in proportion to the voice count, while the audible part adds at about its square root. The mix then carries a DC offset and a slow swell at the musical pulse, and the limiter spends headroom on them. On the densest passage tested, with a dark, heavily filtered library, 77% of the energy sat below 10 Hz. The blocker took that to 1.3% and brought the audible band up 2.7 dB. It takes 30 dB off at 2.6 Hz and moves the lowest piano fundamental, 27.5 Hz, by 0.37 dB. It runs with every limiter setting, `off` included. Like the volume it is linear, so 32-bit float stems still add up to the mix.

## Merlin

`--backend merlin`, or **Extras → Merlin (Convolution)** in the guided renderer, experimental since 1.4.0. Kestrel's loop keeps voices alive and steps through the song a block at a time. Merlin turns the loops around: **the outer loop is the key, and the whole song is inside it.** A note is a sample, shaped by its filter and envelope, started at a frame, so one key's notes for the whole song are that key's sounds convolved with a train of impulses at the note-on frames. It has no voice pool, so there is nothing to steal and no note to drop.

- **A pre-pass ("Arming") reads the file** and counts the notes, pairs each note-on with its note-off so every note's length is known before it is rendered (which is what makes Merlin offline-only), and sizes the work from that. The notes then go into a key store, on disk when they do not fit in memory, grouped by key.
- **Each key is rendered in windows.** The sound of a note is built by the same code as the CPU reference (`--backend cpu`), once for every distinct waveform; notes that share one share the work. The convolution is done in the frequency domain on the GPU, by an FFT written in WGSL with a frequency-domain delay line, and notes of one waveform that start on the same frame are read as one term rather than convolved one by one.
- **A note-off ends the note its own track started,** and none when that track has none sounding there. On a file that lays hundreds of tracks over sixteen channels, pairing by channel and key alone lets one track's short notes end another's long ones. Kestrel's own renderer still pairs by channel, as BASSMIDI does.
- **Channel controllers are followed while a note sounds.** Volume, pan and expression multiply the bus a note is mixed through, tremolo with them. CC74 and CC71 move that bus's filter. Vibrato is one more term in the bend. Portamento is part of the note's waveform. CC72 takes effect at the note-off and during the tail, and CC73 and CC75 replay the envelope of a note they change under.
- **A key with more buses than one GPU binding holds** (2,047 MiB) is rendered in several runs, which add up to the same sound.
- **A pitch bend that keeps moving is followed** by reading a note back through its channel's warped time, so the whole channel shares one clock and its notes still share kernels.
- **The mix is deterministic.** Nothing in it uses a floating-point atomic, and two runs of the same file with the same settings write the same bytes. The limiter, volume and encoder then run on the finished mix, as they do for Kestrel.
- **It is bounded by disk and by time, not by voices.** A file of 200 GB or more, or with more than 25 billion note-ons, is refused before the soundfont loads. The largest file tested, with a key store over a hundred gigabytes, took about 23 minutes on an 8 GB laptop card, and most of that was host work, reading and pairing the notes, rather than the GPU.
- **It cannot be resumed,** because a render's state is spread over every key at once. A render that is stopped keeps nothing.
- **What it does not do yet:** 31-EDO files, `--min-velocity`, `--rts`, per-track renders, analytic phase and layered soundfonts. A release that CC72 makes longer than the soundfont's longest is cut where the longest ends.

Merlin is held to BASSMIDI less closely than Kestrel is. A render of the same file is the same music, not the same bytes: Kestrel's pool lets notes go where it saturates and Merlin lets none go.

## Matching BASSMIDI

Where Kestrel and BASSMIDI disagree, BASSMIDI is taken as the reference, and these were measured against it directly:

- **Tempo changes.** BASSMIDI advances a whole output sample at a time, fires an event -- a tempo change included -- on the first sample whose tick position has reached it, and carries the ticks that ran past a tempo change into the new tempo. Kestrel does the same, and agrees with it to 0.000 ms across 57 sections of back-to-back tempo changes. At ordinary tempos a sample is a fraction of a tick and nothing can be heard; in bursts of changes in the thousands of bpm it adds up to tens of milliseconds.
- **Channel volume** powers on at 100, not 127.
- **LFOs.** SFZ's amplitude and pitch LFOs were measured against BASSMIDI's: a triangle starting at zero, delayed from the note's own start, at the depth, rate and direction it plays them. SF2's run on the same oscillator. Every LFO and modulation envelope counts from its note's own start -- before 1.1.0 they could run up to a block early. They update every 32 frames.
- **Short notes, with `--note-grid`.** BASSMIDI moves each note's envelope in 4 ms steps counted from its note-on, so a note-off only takes effect at the next step, and a release shorter than a step becomes a 4 ms fade. A note one sample long still sounds for 4 ms. With `--note-grid` Kestrel does the same, matched to the sample; without it a note ends on its own note-off, as before. It is off by default because almost no file notices and it costs about 12% of a render, but a file that encodes audio as one-sample notes renders silent without it.
- **Portamento.** CC65 turns it on, CC5 sets the speed and CC84 names the next note's starting key, as in BASSMIDI: a note glides in a straight line in pitch from the channel's last note, and CC5 = 0, the power-on value, means no glide. Kestrel's glides match BASSMIDI's speed to within 0.03%. Mono mode (CC126) is not implemented, so a note struck over a held one glides but does not cut it.
- **MIDI ports.** A track that names a port with the FF 21 meta event gets sixteen channels of its own: channel 6 on port B is not channel 6 on port A. As in BASSMIDI, a port belongs to its track and applies from where it appears, an FF 21 that does not carry exactly one byte is ignored, and channel 10 is drums on every port. **One deliberate difference:** Kestrel keeps sixteen ports, A to P, as Domino does, where BASSMIDI keeps eight. A file that plays on ports I to P renders those parts on channels of their own here, and merged onto A to H in BASSMIDI.
