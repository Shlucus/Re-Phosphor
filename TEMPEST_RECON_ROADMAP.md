# Rephosphor (TEMPEST-Recon): Execution & Roadmap Spec

<!-- Revision: v1.3 (second design-review pass + hardware retarget). Changes from v1.2:
primary target is now 1080p (HackRF reference capture device, RTL-SDR = dev/large-text tier,
USRP B200mini = body-text step-up); honest tiered-CER expectations (HackRF 20 MHz cannot capture
1080p body-text detail; bandwidth, not 8-bit ADC, is the ceiling); minimal G1 path defined before
any training; PoC scope trimmed (Restormer, burst-restore, GAN domain-adaptation, OCR/CTC loss all
deferred to post-G1); complex path = complex single-frame + magnitude stack (phase-coherent complex
stacking deferred); complex requires deep-tempest's modified gr-tempest fork; GT->capture
registration added as a hard requirement; determinism vs latency-budget reconciled; eval baselines
and per-text-size tiers added; clock-drift/CLKIN note. Project renamed rephosphor (repo) / rephos
(package+CLI). See Sections 1.3, 3.3, 6.4, 7.0-7.4, 8.3-8.5, 9, 10, 11, 13.
v1.4: reserved interface hooks for direct signal->text transcription + semantic re-render
(north-star architecture), explicitly fenced OUT of the PoC to protect the demo. See 1.2, 3.4,
10, 13.
v1.5: added an in-repo Obsidian vault for project management (research notes, hardware configs, a
dated capture lab-notebook + experiment log with Dataview-queryable frontmatter). See 5.1, 13. -->


> **Purpose of this document.** This is the build spec and roadmap for a modular pipeline that
> turns sniffed HDMI electromagnetic emanations into a restored, app-identified, colorized,
> upscaled image of the target screen. It is written to be handed to a Claude Code instance as
> the authoritative plan. Read this top to bottom before writing code. Where a decision is still
> open, it is flagged **[DECISION NEEDED]** and must be surfaced to the human (Lucas) before
> locking it in.

---

## 0. TL;DR for the implementing agent

- Build a **staged, file-on-disk pipeline**. Each stage is an independent module with a typed
  input and output contract. No stage reaches into another stage's internals. (Package/CLI: `rephos`;
  repo: `rephosphor`.)
- **Hardware-agnostic by design**: all capture goes through a `CaptureBackend` interface. Backend
  implementations wrap SoapySDR (RTL-SDR built-in, HackRF, USRP, etc.) and a `FileReplayBackend`
  for working with no radio at all.
- **PoC first, but do not paint us into a corner.** Ship a thin working vertical slice
  (capture -> stack -> restore -> display) before building the fancy stages (app classifier,
  colorizer, super-resolution). Final-design hooks are specified so the PoC does not need a
  rewrite later.
- **The whole thing must run with zero hardware** using recorded IQ files and the synthetic data
  generator. That is what makes development fast and demoable.
- Target dev platform: Ubuntu 22.04 / WSL2, Python 3.10, PyTorch + CUDA (RTX 3060 12GB class).

---

## 1. Project scope

### 1.1 What this is
A post-processing and reconstruction toolchain that sits **downstream of TempestSDR / gr-tempest**.
It ingests either (a) raw IQ captures or (b) grayscale frames already reconstructed by TempestSDR,
and produces progressively higher-value output:

1. A cleaner grayscale frame (multi-frame stacking + learned restoration).
2. An identification of which application/software is on screen.
3. A colorized version (color applied from priors, or recovered from physics where possible).
4. An upscaled version suitable for human reading / reporting.
5. A report panel: raw | restored | rendered, with confidence scores and chain-of-custody hashes.

### 1.2 What this is NOT (for the PoC)
- Not a replacement for TempestSDR's frame sync / rastering. We consume its output or its IQ.
- Not a real-time system. PoC is offline/near-real-time. Live is a final-design goal, not PoC.
- Not a magic de-anonymizer. Generative stages can hallucinate; output is labeled accordingly.
- **Not semantic reconstruction (yet).** Direct signal->text transcription and crisp text
  re-rendering are the north-star (3.4, Section 10), NOT the demo. The PoC ships the honest image
  pipeline only. Aiming for the full semantic system before a working demo risks the project never
  reaching a presentable "working product" -- protect the demo by keeping these strictly post-G1.

### 1.3 Proof-of-concept success criteria (the demo gate)
The PoC is a **go** if, on the developer's own rig at a controlled short range against the
developer's own monitor:

- **G1 (restore):** Character Error Rate (CER) is meaningfully lower after the restore stage than
  from raw TempestSDR output. **Report CER in three text-size tiers (large / medium / body)
  separately** so a model that only fixes headlines cannot hide behind the mean. G1 = a clear,
  measured drop over the raw baseline on the large and medium tiers. Body-text CER at 1080p is
  device-limited: achievable on a USRP B200mini, only partial on a HackRF (see 7.0). Realistic bar:
  Deep-TEMPEST's real-world 1080p CER was ~35% with complex input (~44% magnitude-only), not the
  oft-quoted best-case <30%. Baselines to beat: not just raw TempestSDR but also bicubic-upscaled
  raw AND pretrained Deep-TEMPEST with no fine-tune, so "improvement" is not just beating noise.
- **Minimal G1 path (build this FIRST, before any training):** gr-tempest raster -> magnitude
  sigma-clip stack -> pretrained Deep-TEMPEST DRUNet inference. This reproduces a measured CER drop
  in days and de-risks the whole premise. Everything else is optimization on top.
- **G2 (stack):** Multi-frame stacking produces a visibly and measurably cleaner frame than a
  single frame (inter-frame std dev and OCR CER both improve) on a static screen.
- **G3 (classify):** The app classifier distinguishes at least 3 target apps (e.g. VS Code,
  a terminal, a browser) on degraded input at >70% top-1 accuracy on a held-out set.
- **G4 (end-to-end):** The CLI runs capture -> stack -> restore -> classify -> colorize ->
  upscale -> report in one invocation on a recorded capture, producing the report panel.
- **G5 (portability):** The same pipeline runs against a second capture source (a different SDR
  OR a file replay) with only a config change, no code change.

If G1 and G2 hold, the core premise is validated. G3-G5 prove the architecture.

---

## 2. Design principles (these govern every implementation choice)

1. **Stage isolation.** Each stage reads files from an input dir, writes files to an output dir,
   and emits a small JSON sidecar of metadata. Stages communicate only through these artifacts.
   This lets us run, test, cache, and swap any stage alone.
2. **Hardware behind an interface.** Nothing above the capture layer knows what radio produced the
   samples. Built-in SDR vs external SDR vs recorded file are all just backends.
3. **Config over code.** One YAML config per run. Resolution, sample rate, harmonic, model paths,
   stage toggles all live there. No magic numbers in code.
4. **Deterministic and reproducible.** Every run writes a run manifest (config snapshot, git SHA,
   input hashes, seeds). Captures are hashed (SHA-256) for chain of custody.
5. **PoC toggles.** Every heavy stage can be disabled in config. The PoC path turns the generative
   stages to "simple" implementations; the final path swaps the implementation without changing
   the interface.
6. **Evidence vs demo separation.** Any output that contains AI-inferred (not measured) content is
   tagged and watermarked. Reports keep raw + restored as the factual record.

---

## 3. System architecture

### 3.1 Stage graph

```
                 +----------------+
  RF / IQ  --->  | 0. CAPTURE     |  --> raw IQ (.cf32) + capture_meta.json
                 +----------------+
                         |
                 +----------------+
                 | 1. RASTER      |  --> grayscale frames (.png) + sync_meta.json
                 | (TempestSDR /  |      (SKIP if input is already frames)
                 |  gr-tempest)   |
                 +----------------+
                         |
                 +----------------+
                 | 2. STACK       |  --> single stacked frame + stack_meta.json
                 | (align+combine)|
                 +----------------+
                         |
                 +----------------+
                 | 3. RESTORE     |  --> restored grayscale frame + restore_meta.json
                 | (DRUNet et al) |
                 +----------------+
                    |          |
          +---------+          +----------+
          v                               v
  +----------------+               +----------------+
  | 4. CLASSIFY    |               | 5b. (optional) |
  | app id + conf  |               |  OCR text      |
  +----------------+               +----------------+
          |                               |
          +--------------+----------------+
                         v
                 +----------------+
                 | 5. COLORIZE    |  --> colorized frame + color_meta.json
                 | (prior / phys) |
                 +----------------+
                         |
                 +----------------+
                 | 6. UPSCALE     |  --> upscaled frame + upscale_meta.json
                 | (SR for display)|
                 +----------------+
                         |
                 +----------------+
                 | 7. REPORT      |  --> report panel (raw|restored|rendered) + hashes
                 +----------------+
```
Reserved (post-G1, see 3.4): an optional `transcribe` stage sits between RESTORE and REPORT
(signal->text with per-char confidence), and REPORT can optionally re-render that text crisply.
Both are interface hooks only; neither ships in the PoC.

### 3.2 Data contract between stages
Every stage produces, in its output directory:
- The primary artifact(s): `.cf32` for IQ, `.png` for frames (16-bit grayscale where relevant,
  RGB after colorize).
- A `<stage>_meta.json` sidecar: `{ stage, version, input_hashes[], params{}, timing_s, notes }`.
- Frames are named with a monotonic index and the source frame id, so provenance is traceable
  end to end.

Stages are pure functions of (input dir + config). Re-running a stage with unchanged inputs and
config is a no-op (hash-checked cache).

### 3.3 Frame representation (important design choice)
- Between RASTER and RESTORE, keep frames as **2-channel** where possible (the complex-valued
  signal carries both magnitude and phase; Deep-TEMPEST shows using complex samples beats
  magnitude-only). Store as a 2-channel float array (`.npy`) alongside a preview `.png`.
- **RESOLVED (v1.2/v1.3): preserve the complex signal into restore, the cheap way.** Deep-TEMPEST's
  headline gain is complex-over-magnitude input (measured ~35% vs ~44% real 1080p CER). The PoC path
  is **complex single-frame + magnitude stack**: stack magnitude for SNR, and also carry a complex
  single frame into restore. This is exactly what Deep-TEMPEST did (single-frame, complex input).
  **Do NOT build phase-coherent complex frame averaging for the PoC** -- ECC-on-magnitude is not
  phase-coherent and naive complex averaging cancels signal; phase-coherent complex stacking is
  deferred to post-G1. Run the complex-vs-magnitude CER ablation early; it is the cheapest
  high-value experiment.
- **The complex 2-channel path requires deep-tempest's modified gr-tempest fork** (it emits I/Q
  frames). **Stock gr-tempest rasters to magnitude internally and emits no complex frames and no
  sync file.** The Stage-1 adapter writes `sync_meta.json` from the config fed to the flowgraph
  (pin resolution / pixel-rate / h-v offset as config; do not expect to discover them). Section 7.2
  "consume gr-tempest sync" means the fork, configured by us -- not auto-discovery from stock.

### 3.4 Reserved extension points (hooks only; NOT PoC work)
Wired as interfaces now so adding them later is not a refactor. None of these ship in the PoC;
reserving the slots is the whole point so the demo stays small.
- **`transcribe` stage (signal/frame -> text, post-G1).** An optional stage between RESTORE and
  REPORT that spots and reads text directly from the signal (boxes + text + per-character
  confidence), ASR-style with a language-model prior, rather than OCR'ing the restored image. A
  decoder with a language prior can read text that is individually sub-legible. Reserve its module
  slot (`transcribe/`) and a `semantic.json` output `{boxes, text, char_confidences, font_hint}`.
  Do NOT build the model for the PoC.
- **Semantic re-render in REPORT (post-G1).** The report stage may optionally consume `semantic.json`
  to re-typeset crisp text into the restored layout (detected font/size + app-theme color) instead
  of showing only the pixel reconstruction. Reserve the optional input; the re-render path stays off
  for the PoC. This is what turns "blurry image" into a clean, readable screen reconstruction.
- **Guardrail (bind it to the interface from day one):** any re-rendered text MUST carry
  per-character confidence through to the pixels (low-confidence chars dimmed / flagged / shown with
  n-best alternatives), and the composite is ALWAYS watermarked "reconstructed, not a literal
  capture." Crisp re-typeset text that hides a decoder error is a false-evidence generator; the raw
  + restored frames remain the factual record. Evidence/demo separation (principle #6) covers this.

---

## 4. Hardware abstraction layer (the cross-rig requirement)

### 4.1 The interface
```python
class CaptureBackend(Protocol):
    def list_devices(self) -> list[DeviceInfo]: ...
    def open(self, selector: str, cfg: CaptureConfig) -> None: ...
    def set_center_freq(self, hz: float) -> None: ...
    def set_sample_rate(self, sps: float) -> None: ...
    def set_gain(self, db: float | str) -> None: ...   # str for "auto"
    def read_iq(self, n_samples: int) -> np.ndarray: ...  # complex64
    def stream_iq(self) -> Iterator[np.ndarray]: ...
    def close(self) -> None: ...
```

### 4.2 Implementations
- **`SoapyBackend`** (primary). Wraps SoapySDR, which is a vendor-neutral HAL covering RTL-SDR,
  HackRF, USRP, LimeSDR, BladeRF, Airspy and more. One backend, many radios. Device is chosen by a
  Soapy device string (e.g. `driver=rtlsdr`, `driver=hackrf`, `driver=uhd`). This single backend
  satisfies both "rigs with a built-in SDR" and "offloaded external SDR".
  - Linux deps: `soapysdr-module-rtlsdr soapysdr-module-hackrf soapysdr-module-uhd soapysdr-module-lms7`
    plus `python3-soapysdr`.
  - Windows deps: PothosSDR bundle on PATH.
- **`RtlTcpBackend`** (offload case). For a remote radio head (e.g. a uConsole streaming over the
  network): connect to an `rtl_tcp` / SoapyRemote server. This is how "capture on a small rig,
  process on a workstation" works. **Security note:** `rtl_tcp` is unauthenticated. The backend
  must default to connecting over a localhost tunnel (SSH `-L` / WireGuard), never a raw
  `0.0.0.0` exposure. Document this loudly.
- **`FileReplayBackend`** (no hardware). Reads a recorded `.cf32` IQ file and yields it in chunks,
  honoring the configured sample rate for timing. This is the default backend for development,
  CI, and the no-radio demo.

### 4.3 Capability negotiation
`DeviceInfo` reports `sample_rate_range`, `freq_range`, `max_bandwidth`, `tuner`. The pipeline
reads this to warn early when a rig cannot deliver what a resolution/harmonic needs (e.g. an
RTL-SDR's ~2.4 MHz bandwidth vs a HackRF's ~20 MHz). The horizontal-resolution math (Section 7.0)
is computed from these numbers and surfaced to the user before capture.

---

## 5. Repository structure

```
rephosphor/
  README.md
  TEMPEST_RECON_ROADMAP.md        # this file (rename to ROADMAP.md if you like)
  pyproject.toml                  # package + deps (or environment.yml for conda)
  environment.yml                 # conda env "rephosphor"
  vault/                          # Obsidian vault (see 5.1): research + lab notebook, git-versioned
  configs/
    default.yaml
    poc_rtlsdr_480p.yaml
    hackrf_1080p.yaml
    file_replay.yaml
  src/rephos/                     # package + CLI: rephos
    __init__.py
    cli.py                        # entrypoint: rephos <stage|run> --config ...
    config.py                     # pydantic config schema + loader
    pipeline.py                   # orchestrates stages, caching, run manifest
    io_utils.py                   # frame/IQ read-write, hashing, sidecars
    capture/
      base.py                     # CaptureBackend protocol + DeviceInfo
      soapy_backend.py
      rtltcp_backend.py
      file_replay_backend.py
    raster/
      tempestsdr_adapter.py       # shell out to / wrap TempestSDR or gr-tempest
    stack/
      align.py                    # ECC + FFT cross-correlation
      combine.py                  # mean / median / sigma-clip
    restore/
      drunet.py                   # KAIR DRUNet wrapper (load, infer, finetune)
      degrade.py                  # HDMI degradation simulator (synthetic pairs)
      train.py                    # training loop
      eval.py                     # OCR-based CER + PSNR/SSIM
    transcribe/                   # RESERVED, post-G1 (3.4): signal->text spotter+decoder
                                  #   (boxes + text + per-char confidence). Not built for PoC.
    classify/
      model.py                    # ConvNeXt/EfficientNet head
      train.py
    colorize/
      prior.py                    # app-theme palette mapping (evidence mode)
      physics.py                  # multiband color features (stretch goal)
      diffusion.py                # ControlNet (demo mode, optional)
    upscale/
      sr.py                       # Real-ESRGAN / HAT wrapper (display only)
    report/
      panel.py                    # raw|restored|rendered composite + hashes
    datasets/
      screenshots.py              # capture target-app screenshots
      synth.py                    # degrade screenshots into training pairs
  data/                           # gitignored; captures, datasets, checkpoints
  tests/
    test_contracts.py             # each stage honors its I/O contract
    test_file_replay.py           # full pipeline on a tiny recorded capture
  scripts/
    capture_groundtruth.py        # show image on target + record IQ + screenshot pair
    stream_head.sh                # uConsole-side rtl_tcp over SSH tunnel
```

Vendored / external repos (as submodules or pinned installs, NOT copied in):
- `gr-tempest` (git-artes/gr-tempest) + `deep-tempest` (emidan19/deep-tempest) for raster + the
  reference DRUNet restoration and its synthetic simulator.
- `KAIR` (cszn/KAIR) / `DPIR` (cszn/DPIR) for DRUNet architecture + pretrained `drunet_*.pth`.

### 5.1 Project vault (Obsidian) -- knowledge base + lab notebook
Manage the project's knowledge in an Obsidian vault that lives IN the repo (`vault/`), so it is
git-versioned and a Claude Code instance can read it alongside the code. Plain markdown, no lock-in.

```
vault/
  00-overview.md          # home / map-of-content: links to everything + current status
  roadmap.md              # this spec, or a link to TEMPEST_RECON_ROADMAP.md at repo root
  decisions/              # one note per resolved decision (mirrors Section 13)
  research/               # literature notes: deep-tempest, text-sr, parseq, tempest-physics...
  hardware/               # rig configs: hackrf, antenna, lna, uconsole, front-end cascade
  captures/               # LAB NOTEBOOK: one dated note per capture session (template below)
  experiments/            # one note per training/eval run; the synthetic-vs-real CER gap log
  daily/                  # dev log / daily notes
  templates/              # capture + experiment note templates
```

**Why this matters for THIS project (not just tidiness):** the design reviews made per-capture CER
tracking and the synthetic-vs-real gap first-class requirements (8.3, 8.5). The `captures/` and
`experiments/` notes ARE that record. Structured frontmatter makes them queryable:

```
---
date: 2026-12-20
device: hackrf            # rtlsdr | hackrf | b200mini
distance_m: 0.5
through_wall: false
harmonic: 3
center_freq_mhz: 445.5
sample_rate_msps: 20
stack_frames: 120
antenna: lpda-400-1000
lna: true
iq_sha256: <hash>         # chain of custody; ties the note to the capture file
cer_large: 0.08
cer_medium: 0.41
cer_body: 0.78
tags: [capture, phaseA]
---
# what / where / result; links to raw IQ + restored-frame images
```

Plugins worth enabling:
- **Dataview** -- query capture/experiment frontmatter into live tables (e.g. "all captures sorted
  by cer_body", "CER vs distance"). This is what turns the lab notebook into analysis.
- **Templater** -- the capture/experiment templates above.
- **Obsidian Git** -- auto-commit the vault so notes version with the code.

Integration rules:
- The vault is the source of truth for knowledge/notes; the roadmap spec lives in it (or at repo
  root and linked). Code stays in `src/rephos/`; the vault documents it, it does not replace
  docstrings.
- A capture note LINKS to its IQ hash and restored-frame images; do NOT commit large raw IQ or image
  binaries into the vault (gitignore them; keep hashes + paths). Keep the vault text-light.
- The Claude Code instance reads the vault for context and writes capture/experiment notes from the
  templates as runs happen.

---

## 6. Environment setup

### 6.1 System packages (Linux)
- GNU Radio 3.10, `gr-osmosdr`, SoapySDR + modules (see 4.2).
- Build deps for gr-tempest (follow its own README; deep-tempest requires installing gr-tempest
  per its instructions even if gr-tempest is already present elsewhere).
- Tesseract or PaddleOCR for the CER metric.

### 6.2 Python env
- Conda env `rephosphor`, Python 3.10 (matches deep-tempest).
- PyTorch with CUDA matching the dev GPU. Install from `requirements.txt` of deep-tempest + KAIR,
  then our own `pyproject.toml` deps on top.
- Pin everything. Record exact versions in `environment.yml`.

### 6.3 First-run bootstrap
`scripts/bootstrap.sh`:
1. Create conda env, install deps.
2. Clone/submodule gr-tempest, deep-tempest, KAIR.
3. `python KAIR/main_download_pretrained_models.py` (or targeted fetch of `drunet_gray.pth` /
   `drunet_color.pth`) and the deep-tempest pretrained checkpoint.
4. Run `tests/test_file_replay.py` against a bundled tiny capture to prove the install works with
   no radio attached.

### 6.4 Hardware-class notes to encode as warnings
Device tiers (bandwidth sets the horizontal-resolution ceiling, see 7.0):
- **RTL-SDR (~2.4 MHz):** dev/debug tier. 1080p = large text + layout only; use it at 480p for fast
  iteration. Built-in on the owner's handheld.
- **HackRF (~20 MHz, 8-bit, USB), ~$450-550 CAD:** the 1080p reference capture device, but for
  LAYOUT + LARGE TEXT, not clean body text (bandwidth-limited, 7.0). Add a 10 MHz TCXO/GPSDO on
  CLKIN (~$20-40 CAD) for multi-second stacking. Pair with the RF front end in 7.1.
- **USRP B200mini (~50 MHz, 12-bit, TCXO):** the body-text-readable tier -- this is the device
  Deep-TEMPEST used. ~$1,500+ CAD. The step-up when HackRF large-text results are not enough.
- RAM: 16GB system RAM means datasets stream from disk and the stack stage accumulates online
  (Welford), not fully in memory. Design loaders and the stack accordingly.

---

## 7. Stage specifications

### 7.0 The resolution math (drives everything upstream of restore)
Horizontal resolution of a TEMPEST capture ~= sample_rate / line_rate. Vertical resolution is
preserved (each line arrives separately in time). So degradation is **anisotropic**: heavily
smeared horizontally, fine vertically. Off-the-shelf isotropic upscalers will hallucinate.
Consequences baked into the design:
- **Horizontal resolution is fixed at capture by RF bandwidth; stacking and restoration improve SNR
  and deblur within the band but CANNOT recover horizontal detail beyond the captured bandwidth.**
  This is the single most important physical limit in the project. Resolvable horizontal elements
  per line ~= bandwidth / line_rate (1080p60 line rate = 67.5 kHz, pixel clock 148.5 MHz):
  - RTL-SDR 2.4 MHz -> ~1 element per ~62 px at 1080p. Large text / layout only.
  - HackRF 20 MHz -> ~1 element per ~7.4 px. Body glyphs are ~6-8 px wide with ~1 px strokes, so
    body text falls below capture Nyquist; large text (24 px+) survives, medium is partial.
  - USRP B200mini 50 MHz -> ~1 per ~3 px. This is the device Deep-TEMPEST used, and even they called
    50 MHz undersampled (1/3 of the pixel rate). It is the body-text-readable tier.
  - So: target 1080p, but expect readable body text only on the B200mini. HackRF gives layout +
    large text; develop/debug 480p on RTL-SDR where samples-per-line is survivable.
- The restore/upscale models must be trained on **our** anisotropic degradation, not generic blur.
- The capture config computes and displays samples-per-line so the operator knows the ceiling
  before capturing.
- **Do not hardcode 480p into the training data.** Parameterize degradation by the
  **samples-per-line ratio** and train across a range (multi-res curriculum), conditioning the net
  on that ratio the same way DRUNet takes a noise-level channel. One checkpoint then spans
  RTL-SDR-480p through HackRF-1080p, instead of a model that only solves a resolution nobody runs.

### 7.1 Capture (Stage 0)
- Input: config (backend, device selector, center freq / harmonic, sample rate, gain, duration).
- Output: `.cf32` IQ + `capture_meta.json` (+ SHA-256 of the IQ for chain of custody).
- PoC: `FileReplayBackend` and `SoapyBackend` (RTL-SDR for dev, HackRF for the 1080p reference).
  Final: add `RtlTcpBackend` offload, live streaming.
- The harmonic/frequency to tune is computed from the target resolution per the Deep-TEMPEST
  analytical model (choose the harmonic with max energy), not trial and error.
- **RF front end (assumed for real captures):** directional log-periodic antenna (~400-1000 MHz) ->
  low-noise-figure LNA at the feedpoint -> band-pass filter, tuned to a pixel-clock harmonic in the
  ~300-800 MHz range. The LNA sets system noise figure (Friis); mount it first.
- **8-bit ADC gain-staging (HackRF):** 8-bit (~48 dB range) is adequate in clean dev conditions
  *if* the band-pass strips out-of-band blockers (FM, cell) so AGC scales the weak emanation across
  the range. 8-bit is only a real limitation in dirty RF with strong in-band interferers; there the
  12-bit USRP (~72 dB) wins. Bandwidth, not bit depth, is the 1080p ceiling.
- **Clock drift (HackRF):** HackRF One ships a plain ~±20 ppm crystal, not a TCXO, but exposes a
  10 MHz CLKIN. At 148.5 MHz, ±20 ppm ~= ±3 kHz ~= ~3 lines of vertical smear over a 2.5 s stack.
  gr-tempest auto-sync tracks most of it; a ~$20-40 CAD 10 MHz TCXO/GPSDO on CLKIN tightens
  multi-second stacking. The stack stage's alignment must still handle residual sub-pixel drift.

### 7.2 Raster (Stage 1)
- Wrap **deep-tempest's modified gr-tempest fork** (emits complex I/Q frames) to turn IQ into
  synchronized frames. Stock gr-tempest is magnitude-only and emits no sync file; do not rely on it
  for the complex path. Prefer to consume the fork's sync rather than reimplement rastering.
- Output: frames (complex 2-channel where available, else grayscale) + `sync_meta.json` written by
  our adapter from the configured params (resolution, refresh, pixel clock, h/v offset).
- If the input is already frames (user captured with TempestSDR directly), this stage is a
  pass-through import.
- **[DECISION NEEDED]** PoC path: run gr-tempest live and dump frames, vs. record IQ and raster
  offline. Recommend offline-from-IQ for reproducibility and because it lets us iterate without
  the radio.

### 7.3 Stack (Stage 2) -- latency-budgeted accumulation
- Input: a stream/sequence of frames of a (nominally static) screen. **Preserve the complex /
  2-channel representation into this stage** (or persist the aligned N-frame stack). Do NOT hand a
  single averaged grayscale frame to restore as its only input (see 3.3).
- **Driven by a latency budget, not a fixed frame count.** Config exposes `latency_budget_s`, the
  user-facing "accuracy vs delay" slider (e.g. 0.5-5s+). The stage accumulates frames until
  `budget - estimated_downstream_time`, then emits. Frame-count cost scales with refresh rate
  (50 frames is ~0.8s at 60Hz, ~1.0s at 50Hz), so a time budget keeps behavior consistent across
  rigs and resolutions. The operator trades delay for accuracy on one dial.
- **Adaptive early-stop.** Random noise falls off ~sqrt(N), so there is a knee: 10->40 frames
  roughly halves noise std, 40->160 halves again at 4x the time cost. Keep accumulating only while
  the marginal inter-frame improvement exceeds a threshold, capped by the budget. A long budget
  then costs nothing once the image has converged. Default target = the knee; the slider overrides
  up to the cap. Where useful, surface the realized SNR/CER-vs-frames curve so the operator can see
  where more time stops paying.
- Align: ECC (preferred over phase correlation, which measurably worsened results in ITAT 2026).
  Combine: sigma-clipped mean (robust to outlier frames); mean/median selectable. **Phase-coherence
  caveat:** ECC on magnitude is not sub-pixel/phase-coherent, so naive complex frame averaging can
  cancel signal. Either do phase-aware alignment for any complex combination, or stack magnitude
  and feed restore a complex single/stacked frame (see 3.3 / 7.4).
- **SNR, not resolution.** Stacking raises SNR; it adds ZERO horizontal bandwidth, so it cannot
  rescue 1080p body text on a bandwidth-limited capture (see 7.0). Do not oversell the stack stage
  as a resolution fix.
- **Online accumulation at 1080p.** A 2.5 s window at 60Hz is ~150 frames; complex 2-ch float32 is
  ~16 MB/frame -> ~2.5 GB if held in RAM (tight on 16 GB). Accumulate online (Welford for mean/var;
  streaming or capped-window sigma-clip), do not hold every frame. Align on a downscaled frame and
  apply the transform at full res (or FFT-coarse + ECC-refine on a crop) so alignment does not eat
  the whole latency budget on 2 MP frames.
- **Persist the aligned stack only for a few captures (not every run).** The aligned N-frame tensor
  feeds a post-G1 burst/multi-frame restore model (Section 8); it is not a PoC default. Format when
  kept: list of sub-stacks (scene-change splits one capture into several), each `[N,2,H,W]` .npy
  (or sharded), with frame-index ranges. The averaged frame is the PoC restore input.
- **Determinism vs budget.** Budget + early-stop are wall-clock-driven, so the stage is NOT a pure
  function of (input+config) in that mode -- it breaks the hash-cache and reproducibility (principle
  #4). Budget-driven accumulation is **live-only**; in replay / CI / eval runs, **pin `n_frames`** so
  results are deterministic and cacheable.
- **Scene-change reset (REQUIRED, and it is ours to build).** A long accumulation window only helps
  on static content; if the screen changes mid-window, the stack smears. Neither upstream reference
  handles this: Deep-TEMPEST is single-frame (no temporal accumulation at all), and the ITAT 2026
  stacking work explicitly assumes a static scene. So we add it. Detect a frame-delta spike
  (normalized cross-frame residual over `scene_change_threshold`) and, on a spike, flush the
  accumulator and restart. This makes a long budget safe: free on static content, self-correcting
  the instant the screen changes. Without it, a long slider value actively degrades output during
  any activity (scrolling, typing, video). **Guard against false triggers** (cursor blink, clock
  ticks, AGC fluctuation) with spatially-localized change detection and threshold hysteresis, so a
  single blinking region cannot flush a converging stack.
- **Budget split (final-design hook, wire the plumbing now).** Later the same budget can be shared
  with an iterative restore (DPIR-style iterations consuming leftover time). For the PoC the budget
  drives accumulation only; keep the budget a single pipeline-level input so the restore stage can
  draw from it later with no interface change.
- Output: one stacked frame + `stack_meta.json` (N actually used, realized latency, alignment
  method, inter-frame std dev before/after, scene-reset count).
- **Implement early.** Satisfies gate G2 and boosts every downstream stage. The "astrophotography"
  trick: static content reinforces, noise cancels.

### 7.4 Restore (Stage 3) -- the learned core, see Section 8
- Input: stacked frame (complex/2-channel preferred) and/or the aligned N-frame stack.
- Output: restored grayscale frame + `restore_meta.json`.
- **The degradation is blur-dominated, not AWGN.** DRUNet is a Gaussian *denoiser* prior; this is
  an anisotropic deblur/inverse problem. **PoC backbones = DRUNet (warm-start baseline, has the
  pretrained TEMPEST checkpoint) + NAFNet only.** NAFNet is the one strong step past DRUNet that
  fits a 12GB 3060; expect it to win on blurred text. Add NAFNet only if DRUNet plateaus.
- **Deferred to post-G1 (do NOT build for the PoC):** Restormer (transposed-attention is VRAM-hungry
  on 12GB for marginal gain over NAFNet here), and burst/multi-frame joint restore (adds alignment
  plumbing, a custom arch, more VRAM, and N-frame-stack storage). Both are research-ceiling items,
  not PoC defaults. Stack-then-restore is the PoC path.
- **Research-ceiling path (post-G1):** a model-based / unrolled or plug-and-play loop that uses the
  known HDMI forward operator (our synthetic simulator *is* that operator) instead of a black box.

### 7.5 Classify (Stage 4)
- Input: restored (and/or degraded) frame.
- Output: `{app: label, confidence: float, topk: [...]}`.
- Model: ConvNeXt-Tiny or EfficientNet, fine-tuned on **degraded** screenshots (train on the same
  degradation the model will see at inference). Layout features (sidebars, title bars, ribbons)
  survive noise better than text, so they carry the signal.
- PoC: 3-5 app classes, trained on synthetically degraded screenshots. Prototype fast with
  zero-shot SigLIP / a local VLM before committing to a trained head.

### 7.6 Colorize (Stage 5)
- **Evidence mode (PoC default):** k-means the restored grayscale levels, map clusters to the
  identified app's known theme palette, overlay OCR'd text. Deterministic, honest, reproducible.
- **Physics mode (stretch):** multiband color feature extraction (Cambridge 2025 approach) to
  recover true color where the capture supports it.
- **Demo mode (optional, clearly watermarked):** ControlNet diffusion conditioned on the app
  label. Looks great, invents detail, never goes in a report as fact.
- Output: colorized frame + `color_meta.json` (mode, palette source, inferred-vs-measured flag).
- Note from the literature: single-capture RGB->intensity is non-injective, so deterministic color
  inversion from one capture is "principally impossible" (ITAT 2026). That is exactly why
  app-prior colorization (a statistical prior) is the novel, defensible contribution.

### 7.7 Upscale (Stage 6)
- **Only after restore.** Never run a generic SR model on raw TEMPEST frames.
- Pre-upsample the stacked/restored frame to native aspect with bicubic (turns the awkward
  non-square scale into a plain restoration problem), then apply HAT or Real-ESRGAN 2x for
  presentation.
- For the research-honest path, the "upscaling" that matters is the restore model trained on
  anisotropic degradation; display SR is cosmetic.
- Output: upscaled frame + `upscale_meta.json`.

### 7.8 Report (Stage 7)
- Compose a panel: raw | restored | rendered(colorized+upscaled), each with its confidence and
  provenance. Include the capture SHA-256 and run manifest for chain of custody.
- Evidence vs demo clearly separated. AI-inferred content watermarked.

---

## 8. The restore + upscale deep dive (the part that actually determines success)

This is where the project lives or dies, so it gets its own section.

### 8.1 Why not an off-the-shelf upscaler
The degradation is anisotropic (Section 7.0) and signal-dependent (complex, non-linear
RGB->emission mapping). Generic SR assumes isotropic blur and clean priors; it will fabricate
plausible-but-wrong text. We need a model trained on our own forward degradation model.

### 8.2 The forward model / synthetic data (do this FIRST)
1. `datasets/screenshots.py`: collect thousands of screenshots of target apps at the target
   resolution (e.g. 640x480), with ground-truth text.
2. `restore/degrade.py` + deep-tempest's simulator: pass each screenshot through the HDMI
   emanation + SDR capture degradation, parameterized by **our** sample rate and harmonic, to
   produce (degraded, clean) pairs.
3. **Domain randomization is mandatory, not optional augmentation.** Randomize over forward-model
   params so the real distribution sits *inside* the training support: sample-rate jitter, gain,
   phase offset, SNR sweep, multipath taps, center-freq drift, quantization, tuner nonlinearity.
   Plain noise/gain augmentation is not enough; a simulator that misses these trains a model that
   aces synthetic and collapses on real.
4. **Noise-space domain adaptation is conditional, not day-one.** Domain randomization (item 3) is
   the mandatory cheap 90%. Only if the measured synthetic-vs-real CER gap stays large after DR +
   real fine-tune, add the adversarial discriminator (train so synthetic and real degraded images
   are indistinguishable; "Denoising as Adaptation," arXiv:2406.18516). It is instability you may
   never need.
5. This synthetic generator is the moat: it lets us train and iterate with no radio, and it makes
   the model match our hardware. Deep-TEMPEST itself generated ~half its training pairs
   algorithmically for the same reason.

### 8.3 Real paired data (the fine-tune set)
Make `scripts/capture_groundtruth.py` an **unattended corpus-cycling capture harness**, not a
one-shot script: programmatically render screens from a text corpus with known ground truth, cycle
through fonts, sizes, themes, apps, and gain settings, and record IQ + screenshot pairs for hours.
**Diversity matters more than raw count.** Scope real data in the **hundreds to thousands** of
pairs, not "a few": Deep-TEMPEST needed ~1300 real captures even with ~2200 synthetic.
- **Sub-pixel GT->capture registration is a HARD requirement (the sneaky fatal detail).** The
  ground-truth screenshot and the capture are offset and on a non-square scale; without aligning
  them (offset + scale) per pair, the model trains on misaligned pairs and learns blur/mush. Add a
  registration step to the harness; this is as important as the captures themselves.
- **Split the held-out set by monitor / font / app, NOT randomly.** A random split leaks (same
  monitor/font in train and test) and inflates CER. The split must enforce the eval's unseen axes.
- Fine-tune on the rest after synthetic pretraining.

### 8.4 The model
- PoC backbones behind one restore interface (benchmarked on CER):
  - **DRUNet (UNetRes, KAIR)** -- warm-start baseline. Noise-level channel (sigma as a 4th channel),
    one checkpoint spans strengths. Start from deep-tempest's pretrained weights
    (`main_test_drunet.py` / `main_finetuning_drunet.py` in `deep-tempest/end-to-end/`).
  - **NAFNet** -- best-in-class deblur, light enough for a 12GB 3060. Add if DRUNet plateaus.
  - Restormer + burst/multi-frame joint restore are **deferred to post-G1** (see 7.4). Do not build
    them for the PoC.
- Training: 256px patches (the ~7 px horizontal support fits well inside 256).
  - **PoC loss = L1 + gradient/edge.** Deep-TEMPEST reached ~35% real CER with standard losses and
    no OCR loss, so this is enough to clear G1.
  - **OCR/text-prior (recognition-space) loss is staged in AFTER L1+edge trains end-to-end**, not a
    G1 prerequisite. It needs a frozen differentiable recognizer + text masks + stability tuning
    (CTC on early garbage outputs is unstable). Masks come from the GT screenshot (synthetic has
    glyph boxes; for real pairs OCR the GT screenshot, never the degraded one). **No adversarial/GAN
    term on the evidence path** -- it hallucinates glyphs.
  - **Sim-to-real:** domain randomization (8.2) is mandatory and cheap. Noise-space GAN adaptation is
    **conditional on the measured synthetic-vs-real gap after DR + real fine-tune** -- add the
    discriminator only if the gap stays large; it is instability you may never need.
  - Synthetic first, then real pairs at a low LR. Config via `end-to-end/options/train_drunet.json`
    style JSON, wrapped by our `restore/train.py`.
- The deep-tempest `end-to-end/` scripts to lean on: `folder_simulation.py` (synthetic captures),
  `main_train_drunet.py` / `main_finetuning_drunet.py` (train/finetune), `main_test_drunet.py`
  (inference), `tempest_evaluation.py` (eval). `optuna_drunet.py` exists for hyperparameter search
  if we want it later.

### 8.5 Evaluation (measure the right thing)
- Primary metric: **OCR Character Error Rate** against ground truth (use a strong OCR, PaddleOCR),
  not PSNR. Realistic bar: Deep-TEMPEST's real 1080p CER was ~35.3% complex / ~43.6% magnitude, not
  the best-case <30%. Measure against that, not the headline.
- **Report CER in text-size tiers (large / medium / body)**, not a single mean -- a model that only
  fixes headlines must not hide behind the average (ties to the 1080p bandwidth limit, 7.0).
- **If an OCR loss is used in training, the eval metric MUST use a different OCR engine** than the
  loss, or you are optimizing the metric directly.
- **Baselines must include bicubic-upscaled raw AND pretrained Deep-TEMPEST (no fine-tune)**, not
  just raw TempestSDR, so "improvement" is not a strawman.
- **Held-out axes must include unseen monitor, unseen fonts, unseen apps, unseen SDR.** CER on one
  monitor/font/app/SDR is how you fool yourself. Report the **CER distribution and worst-case**, not
  just the mean; add word error rate and per-character confusion.
- **Track the synthetic-only vs real-finetuned CER gap as a first-class number, every run.** That
  gap is the sim-to-real health signal; if it is large and not shrinking, the simulator is wrong.
- Sanity-check the metric isn't saturated: if raw and restored both OCR at ~100% CER the gain is
  invisible, and a weak OCR masks real improvement. Add a small human-readability check.
- Secondary: PSNR/SSIM for regression tracking, inter-frame std dev for the stack stage.

### 8.6 The upscale decision
- "Upscale" in the user-facing sense = (restore trained on anisotropic degradation) THEN
  (bicubic to native) THEN (optional cosmetic SR). The intelligence is in the restore model; the
  SR at the end is presentation polish. Do not confuse the two in code or in the report.

---

## 9. Config schema (pydantic)

```yaml
# Primary example = hackrf_1080p.yaml. poc_rtlsdr_480p.yaml is the dev/debug rung.
run:
  name: hackrf_1080p
  seed: 1337
  stages: [capture, raster, stack, restore, classify, colorize, upscale, report]
capture:
  backend: soapy            # soapy | rtltcp | file_replay
  device: "driver=hackrf"   # dev: "driver=rtlsdr"
  center_freq_hz: null       # null => compute from target + harmonic
  sample_rate_sps: 20.0e6    # HackRF; RTL-SDR dev = 2.4e6
  gain: auto
  duration_s: 10
  harmonic: 3                # a pixel-clock harmonic in ~300-800 MHz
raster:
  output: complex            # complex | magnitude (complex needs deep-tempest's gr-tempest fork)
target:
  resolution: [1920, 1080]   # dev rung: [640, 480]
  refresh_hz: 60
stack:
  latency_budget_s: 2.5      # user slider: accuracy vs delay (0.5-5+); LIVE-ONLY
  n_frames: auto             # auto => budget-driven (live); PIN an int for replay/CI/eval (deterministic)
  early_stop: true           # stop at the sqrt(N) knee within budget
  early_stop_threshold: 0.02 # marginal inter-frame improvement floor
  align: ecc                 # ecc | fft_xcorr | none
  combine: sigma_clip        # mean | median | sigma_clip
  scene_change_reset: true   # flush accumulator on scene change (ours; not in deep-tempest)
  scene_change_threshold: 0.15
restore:
  model: drunet
  checkpoint: checkpoints/drunet_tempest_ft.pth
  channels: 2                # 2 => complex path; 1 => magnitude-only (PoC)
classify:
  enabled: true
  model: convnext_tiny
  checkpoint: checkpoints/app_clf.pth
  classes: [vscode, terminal, browser]
colorize:
  mode: prior                # prior | physics | diffusion | none
upscale:
  method: realesrgan         # realesrgan | hat | bicubic | none
  scale: 2
report:
  evidence_only: false       # true => omit diffusion/demo content
```

---

## 10. Roadmap / phased plan

Each phase ends in a demonstrable artifact. Do not start a later phase before the earlier gate.

### Phase A -- Skeleton + no-radio vertical slice (week 1)
- Repo, config schema, CLI, pipeline orchestrator, I/O + hashing + sidecars.
- `FileReplayBackend` + a bundled tiny IQ sample.
- Raster adapter (consume gr-tempest output OR import pre-made frames).
- Stack stage (align + sigma-clip). **Satisfies G2 groundwork.**
- `tests/test_contracts.py`, `tests/test_file_replay.py` green.
- **PHYSICAL REALITY CHECK (the true go/no-go, do NOT skip).** As soon as a radio is available,
  take one best-case real capture: static screen, large high-contrast text, short cheap HDMI cable,
  close range. Confirm a human or OCR can recover *anything*, and record the raw real CER. If the
  per-line SNR ceiling is below what any model could invert, every downstream stage is wasted. This
  gate currently has no model dependency, so it must happen before heavy model investment, not in
  Phase C.
- **Exit:** `rephos run --config file_replay.yaml` produces a stacked frame with no hardware, AND
  the physical reality check shows recoverable signal exists.

### Phase B -- Restore + the synthetic pipeline (weeks 2-3)
- `datasets/screenshots.py` + `restore/degrade.py` synthetic generator.
- DRUNet wrapper, load pretrained, inference path.
- `restore/eval.py` with OCR CER.
- Fine-tune on synthetic; measure CER vs raw baseline. **Targets G1.**
- **Pull a small real reality-check set forward into this phase.** Capture a handful of real pairs
  now (not in Phase C) and measure the synthetic-only vs real CER gap in weeks 2-3. Learning the
  sim-to-real gap early is what prevents discovering a fatal transfer problem after weeks of work.
- Run the **complex-vs-magnitude CER ablation** here (cheapest high-value experiment).
- **Start from the minimal G1 path** (raster -> magnitude stack -> pretrained DRUNet inference)
  before any training, to reproduce a measured CER drop fast. Then fine-tune. Add NAFNet only if
  DRUNet plateaus. Restormer/burst are post-G1.
- **Do not build classify/colorize yet.** They do not move CER; they wait for Phase D and must not
  pull effort before G1 holds on real data.
- **Exit:** measured CER improvement on held-out synthetic AND a real reality-check number; restore
  stage in the pipeline.

### Phase C -- Capture on real hardware (parallel with B once a radio is on hand)
- `SoapyBackend` (RTL-SDR). `scripts/capture_groundtruth.py` for real pairs.
- Capability negotiation + resolution-math warnings.
- Fine-tune restore on real pairs. Re-measure CER. **Confirms G1 on real data.**
- **Exit:** end-to-end on a real capture of the dev's own monitor.

### Phase D -- Classify + colorize + upscale (week 4)
- App classifier trained on degraded screenshots. **Targets G3.**
- Evidence-mode colorizer (palette from app theme). Display SR.
- Report panel with provenance + hashes. **Targets G4.**
- **Exit:** full pipeline, report panel, demo-ready.

### Phase E -- Portability + offload (week 5)
- `RtlTcpBackend` + `scripts/stream_head.sh` (SSH-tunneled). Run pipeline against an offloaded
  radio head and against a second SDR via config only. **Targets G5.**
- **Exit:** PoC demo + go/no-go writeup.

### Beyond PoC (keep in mind, do not build yet)
- Live / near-real-time mode. Physics-based color recovery. Diffusion demo mode. uConsole-class
  edge capture profiles. Possible writeup for a venue (WOOT / ITAT-CEUR): the app-identified
  colorization + anisotropic SR angle appears to be an unfilled gap; a 2026 paper explicitly lists
  learning-based color from priors as future work. Verify novelty with a full literature search
  (Scholar, IEEE Xplore, Chinese-language EMC journals) before any novelty claim.
- **North-star architecture: semantic screen reconstruction (the payoff, explicitly post-demo).**
  Reframe the endgame from pixel restoration to a three-part semantic reconstruction: (1) **decode
  text from the signal** (the `transcribe` stage, 3.4 -- signal->text with a language prior, which
  can read what the eye cannot), (2) **estimate layout + style** (restore + app-classifier), (3)
  **re-render crisp text** into the reconstructed frame (semantic re-render in REPORT, 3.4). This is
  what makes the output read as "magic" and is the more novel/publishable angle (Deep-TEMPEST stops
  at the pixel image). Why it is a separate arm: it is the stronger path for *extracting secrets*
  (text), where the image pipeline is the proof that *capture works*. Build the honest image
  pipeline first; layer this on after G1. The infrastructure hooks are reserved in 3.4; the models
  are NOT built before the demo. The confidence-to-pixels guardrail (3.4) is mandatory the instant
  any re-render exists -- a crisp wrong password looks like ground truth.
- **Scope discipline (why the above is fenced off):** aiming for the full semantic system before a
  working demo is how this project dies without ever showing a "working product." The PoC is the
  honest image pipeline (G1-G5) and nothing more. Every item in this "Beyond PoC" list has a
  reserved hook but no PoC implementation, on purpose.

---

## 11. Risk register

| Risk | Impact | Mitigation |
|---|---|---|
| Owner expects 1080p body text on HackRF; physically bandwidth-limited | Disappointment no model can fix | Retier the promise (HackRF = layout + large text); use B200mini for body text, or drop to 720p/480p; report CER per text-size tier |
| HackRF clock drift breaks multi-second stacking | Vertical smear, failed frame sync | gr-tempest auto-sync + 10 MHz TCXO/GPSDO on CLKIN + sub-pixel drift handling in the stack align |
| GT->capture pairs misaligned | Model trains to mush, real CER never improves | Sub-pixel registration (offset+scale) in the capture harness as a hard step |
| RTL-SDR bandwidth too narrow for readable text | Restore never hits good CER at 1080p | Dev at 480p; HackRF for large text, B200mini for body text; measure, do not assume |
| Synthetic degradation doesn't match real captures (TOP RISK) | Model aces synthetic, collapses on real | Domain randomization over forward-model params + noise-space domain adaptation + a tracked synthetic-vs-real CER gap; real reality-check set in Phase B, not C |
| Physical SNR ceiling too low for any recoverable text | Entire project is moot | Phase A physical reality check before model investment; measure raw real CER on a best-case capture |
| Stacking destroys phase / cancels signal | Restore starved of the complex signal it needs | Preserve complex into restore; phase-aware alignment for any complex combination; measure complex-vs-magnitude CER |
| OCR metric saturation or gaming | Real gains invisible or masked | Strong OCR (PaddleOCR); report edit distance + per-char + WER; sanity-check both ends; human readability check |
| Scene-change reset false triggers (cursor, clock, AGC) | Good accumulator flushed, accuracy drops | Spatially-localized change detection; threshold hysteresis; ignore known-dynamic regions |
| Warm-start checkpoint bakes in Deep-TEMPEST's sample-rate/harmonic | Finetune can't fully undo mismatch | Also train from scratch on our simulator as a control |
| 3060 12GB VRAM ceiling for transformer/burst nets | OOM on Restormer/burst at large patches | Patch-based train/infer, gradient checkpointing, NAFNet as the light strong option |
| Model trained to a resolution/rig that won't deploy | Solves a config nobody runs | Multi-res curriculum; condition on samples-per-line ratio |
| Generative stages hallucinate content | Wrong "evidence" | Evidence/demo separation; watermark inferred content; reports use raw+restored only |
| Workspace / agent session not persistent | Lost work between sessions | Everything in a git repo from day one; agent commits frequently |
| rtl_tcp exposed on a client network | Self-inflicted finding during an engagement | Backend defaults to localhost + SSH/WireGuard tunnel; never bind 0.0.0.0 |
| Scope creep into live/real-time too early | PoC slips | Phase gates; live is explicitly post-PoC |

## 12. Legal / scope guardrail
Through-wall or any capture of a screen that is not the developer's own or an explicitly in-scope,
written-authorized engagement asset is interception. All development and demos use the developer's
own equipment or a signed engagement. Bake this into the README and the report footer.

---

## 13. Open decisions to confirm with the human before/at kickoff

**Resolved (locked in v1.1):** Accumulation is driven by a user-facing latency budget / "accuracy
vs delay" slider (`latency_budget_s`), with adaptive early-stop at the sqrt(N) knee and a REQUIRED
scene-change reset (Section 7.3). Build this into the Stack stage from Phase A; it is not optional
and not a post-PoC item.

**Resolved (locked in v1.2, from design review):** (a) Preserve the complex signal through
stacking; an averaged grayscale frame is never the only input to restore (3.3). (b) DRUNet is the
warm-start baseline (7.4). (c) No adversarial term on the evidence path (8.4). (d) Domain
randomization is mandatory for sim-to-real (8.2). (e) Phase A gets a physical reality check; Phase B
gets an early real reality-check set (Section 10).

**Resolved (locked in v1.3, second review + hardware retarget):** (a) Primary target 1080p; HackRF
is the reference capture device but for LAYOUT + LARGE TEXT (bandwidth-limited), B200mini is the
body-text tier, RTL-SDR is dev/480p (6.4, 7.0). (b) Build the minimal G1 path (raster -> magnitude
stack -> pretrained DRUNet) before any training (1.3). (c) PoC scope trimmed: Restormer, burst
restore, GAN domain adaptation, OCR/CTC loss, phase-coherent complex stacking are all deferred to
post-G1 (7.4, 8.2, 8.4). (d) PoC complex path = complex single-frame + magnitude stack; complex
requires deep-tempest's gr-tempest fork (3.3, 7.2). (e) GT->capture registration is a hard
requirement (8.3). (f) Budget-driven stacking is live-only; pin n_frames for replay/CI/eval (7.3).
(g) Eval adds per-text-size tiers + bicubic/pretrained-DT baselines; metric OCR != loss OCR (8.5).
(h) Project renamed rephosphor (repo) / rephos (package+CLI).

**Resolved (locked in v1.4):** North-star = semantic screen reconstruction (decode text from the
signal, then re-render crisp text into the restored layout; 3.4, Section 10). Infrastructure hooks
reserved (a `transcribe/` slot + an optional `semantic.json` input to REPORT); the models are
post-G1 and explicitly OUT of the demo to keep scope small and the demo reachable. Any re-render
must carry per-character confidence to the pixels and be watermarked "reconstructed."

**Resolved (locked in v1.5):** Project knowledge is managed in an in-repo Obsidian vault
(`vault/`, Section 5.1): research notes, hardware configs, a dated capture lab-notebook and an
experiment log with structured, Dataview-queryable frontmatter, git-versioned with the code. The
per-capture CER tiers and the synthetic-vs-real gap records live here.

1. ~~PoC frame channels~~ **RESOLVED (v1.2):** preserve complex through stacking (not magnitude-only
   throughout); the PoC restore may still consume magnitude first, but the complex path must exist
   and the complex-vs-magnitude ablation must be run.
2. **[DECISION NEEDED]** Raster path: offline-from-IQ (recommended, reproducible) vs live
   gr-tempest frame dump.
3. **[DECISION NEEDED]** Packaging: conda `environment.yml` only, vs conda + `pyproject.toml`
   editable install (recommended for clean imports).
4. **[DECISION NEEDED]** Which 3-5 target apps for the PoC classifier.
5. **Name RESOLVED:** repo `rephosphor`, package/CLI `rephos`. **Still open:** repo host (private
   GitHub recommended) so the agent can commit and resume across sessions.

---

## 14. Instructions to the implementing Claude Code instance
- Read this whole file first. Treat Section 2 (design principles) and Section 3 (contracts) as
  non-negotiable. Everything else is the plan; flag deviations.
- Start at Phase A. Do not scaffold the generative stages before the vertical slice runs on
  `file_replay`.
- Keep stages pure and file-driven. Write the sidecar JSON and run manifest from the start, not as
  an afterthought.
- Commit after each working stage. Keep `data/` gitignored.
- Surface the Section 13 decisions to the human before locking choices that would force a later
  refactor.
- When wiring external repos (gr-tempest, deep-tempest, KAIR), pin versions and follow their own
  install instructions (deep-tempest requires installing gr-tempest per its guide even if present
  elsewhere).

---

## References (verify before citing as novelty)
- Deep-TEMPEST: Fernandez et al., 2024. arXiv:2407.09717. Repo: github.com/emidan19/deep-tempest.
- KAIR / DRUNet / DPIR: github.com/cszn/KAIR, github.com/cszn/DPIR. Zhang et al., "Plug-and-Play
  Image Restoration with Deep Denoiser Prior," TPAMI 2021.
- gr-tempest: github.com/git-artes/gr-tempest.
- SoapySDR HAL: github.com/pothosware/SoapySDR.
- Multi-frame stacking + color discussion: Gurova & Ostertag, ITAT 2026 (CEUR Vol-4323, paper40).
- Multiband pixel color classification: Erdeljan & Kuhn, Cambridge, EMC 2025.
- Screen Gleaning (content classification): Liu et al., NDSS 2021.
- Restoration backbone comparison (DRUNet vs Restormer/NAFNet/SwinIR; X-Restormer): A Comparative
  Study of Image Restoration Networks for General Backbone Network Design, arXiv:2310.11881.
- NAFNet: Simple Baselines for Image Restoration, arXiv:2204.04676. Restormer: arXiv:2111.09881.
- Sim-to-real for restoration: Denoising as Adaptation (noise-space domain adaptation),
  arXiv:2406.18516.
- Text-aware / recognition-driven SR: Scene Text Image Super-Resolution in the Wild (TSRN),
  arXiv:2005.03341; TextSR with OCR guidance, arXiv:2505.23119.
- Burst / multi-frame restoration: Burst Image Restoration and Enhancement (BIPNet),
  arXiv:2110.03680; Deep Burst Denoising, arXiv:1712.05790.
