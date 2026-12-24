# Re-Phosphor (`rephos`)

Reconstruct what is on a monitor from the unintended electromagnetic emanations of its HDMI cable
(TEMPEST / van Eck), captured with a software-defined radio, then clean the noisy raster into a
readable image. Sits downstream of gr-tempest / TempestSDR and extends the open Deep-TEMPEST work.

```
capture -> raster -> stack -> restore -> classify -> colorize -> upscale -> report
   ✅        ✅        ✅        ✅      -------------- Phase D --------------
```

> ## ⚠️ Legal / scope (non-negotiable)
> Capture **only** equipment you own, or assets explicitly in scope under a **written-authorized**
> engagement. Through-wall capture, or capturing any screen that is not yours or in scope, is
> **interception** and is illegal in most jurisdictions (e.g. Canada Criminal Code s.184, US
> 18 U.S.C. §2511). This notice is also written into every capture sidecar and run manifest, and
> will be in the report footer.

## Status: Phase B, minimal G1 path

Built: config schema, CLI, stage orchestrator with hash-checked caching, SHA-256 sidecars + run
manifest, `FileReplayBackend`, a deterministic synthetic IQ sample, the raster stage (including an
offline port of the deep-tempest gr-tempest chain), the stack stage (ECC align, sigma-clip, latency
budget, early-stop, scene-change reset), and the restore stage (pretrained DRUNet inference).
Not built yet: the synthetic degradation generator, OCR CER evaluation and fine-tuning (rest of
Phase B), classify/colorize/upscale/report (Phase D), `RtlTcpBackend` (Phase E). `SoapyBackend`
is written but untested on hardware (Phase C).

## Quick start (no radio)

```bash
conda env create -f environment.yml && conda activate rephosphor   # or: pip install -e .[dev]
rephos make-sample                          # data/samples/tiny.cf32 (deterministic, ~0.5 MB)
rephos run  -c configs/file_replay.yaml     # capture -> raster -> stack, outputs in runs/file_replay/
rephos run  -c configs/file_replay.yaml     # second run: every stage "cached"
rephos info -c configs/hackrf_1080p.yaml    # resolution math BEFORE you capture
pytest
```

Replay a real `rtl_sdr` recording (raw `.cu8` works as-is):

```bash
rtl_sdr -f 403e6 -s 2.4e6 -n 24000000 data/cap_480p.cu8
rephos run -c configs/poc_rtlsdr_480p.yaml --set capture.backend=file_replay \
  --set capture.source_path=data/cap_480p.cu8 --set capture.duration_s=null
cat runs/poc_rtlsdr_480p/01_raster/sync_meta.json   # measured refresh rate, averaging, lock
```

`capture.center_freq_hz` must be the frequency the radio was tuned to, and `target` the mode of the
screen. The picture is `02_stack/stacked.png`; with a faint leak a longer recording gives a clearer one.

## Live view

On Linux, once:

```bash
git clone https://github.com/Shlucus/Re-Phosphor && cd Re-Phosphor && ./install.sh
```

From then on `rephos` opens the live window from any folder, and so does the Re-Phosphor icon in the
menu. `./install.sh` again updates it after a `git pull`, `./install.sh --remove` takes it away. On
Windows and macOS: `pipx install git+https://github.com/Shlucus/Re-Phosphor`.

```bash
rephos                         # find a screen, show it and follow it
rephos live --full-search      # list every screen in reach first, then pick one
rephos scan --pictures found/  # just list them, with a small picture of each
```

The window first asks which radio to use (it remembers the last one; `--radio` skips the question),
then shows what the search is doing, and changes to the live picture as soon as there is one.

Nothing has to be typed in. The finder knows about 180 video modes. It listens near the multiples of
their pixel clocks for the steady tone every HDMI link leaks, which is much easier to hear than the
picture. Screens of the same kind are told apart by the few ppm their clocks differ. The chosen one
is then shown at the frequency where its picture (not just its tone) stands out most, with as much
gain as the radio takes. When the antenna moves and the signal fades, frequency and gain are picked
again for the same screen. The first screen with a picture is shown at once. More screens in the window
goes on with the search for a few seconds, and pressed again it looks more thoroughly; `--full-search`
does all of it first (about half a minute). Then step through the screens with Screen, or type a number
and Enter.

The strip beside the picture shows what the radio hears. On top is the band it is tuned to, live,
with the tone the picture is locked on in green. Below is every multiple of the screen's pixel clock:
the longer the bar, the clearer its picture when it was last measured. The thin outline is the
strength of its signal, which alone does not make a picture. A dot is not measured yet, and a dark bar
is from before the signal changed. Click one to go there.

The controls under it are on three tabs. Live is for the radio:

| Control | Keys | |
|---|---|---|
| Band | Up, Down | next multiple of the pixel clock |
| Gain | `+`, `-` | of the radio |
| Average | `[`, `]` | longest averaging: longer is cleaner, shorter follows faint changes sooner |
| Automatic | `a` | back to picking band and gain by itself, after you set one by hand |
| Measure all | | listen at every multiple once, which takes some seconds |
| More screens / Find screens | | go on with the search for other screens / start a new one |
| Save picture | | a `.png` in the current folder |

Picture is for how the picture is shown. None of it touches the reception, and all of it can be on
together:

| Control | Keys | |
|---|---|---|
| Strength / Phase | `p` | Strength shows how strong the signal is at every spot. Phase uses the timing of its waves too: the background is dark, and everything of another color stands out, also where it is equally strong. The window opens with Phase. A white page looks black in it: Invert turns that round |
| Heat / Gray | `h` | dark is purple, bright is orange and yellow |
| Invert | `i` | dark becomes bright: light text on a dark page is often easier to make out |

The dark controls there, and Apply on the Manual tab (frequency, gain and mode typed in by hand), are
not built yet.

Tab hides the strip, `--no-sidebar` leaves it out. With `--freq` there is no search, so only the band
in use is measured, and a recording (`--file`) can only change its averaging.

| Radio | `--radio` | Needs |
|---|---|---|
| RTL-SDR | `rtl`, or `rtl:1` for the second one | `rtl_tcp` (package `rtl-sdr`) |
| RTL-SDR on another machine | `rtl_tcp://HOST:PORT` | a tunnel: `rtl_tcp` has no password |
| HackRF (not tried on the device yet) | `hackrf` | `hackrf_transfer` |
| Airspy, SDRplay, LimeSDR, USRP, ... (not tried yet) | `soapy:driver=...` | SoapySDR's Python module |

`--mode 1920x1080@60` looks for one mode only, which is faster. `--low` and `--high` set the search
range. `--freq 320.2e6 --mode 800x600@60` skips the search. Modes faster than 340 MHz (4K at 60 Hz)
are scrambled on the cable and can't be shown. If two screens share one clock, as two outputs of one
graphics card may, they can't be told apart.

## Restore with the pretrained Deep-TEMPEST model

```bash
# 1. install torch with the command pytorch.org gives for your CUDA version (CPU also works)
pip install -e '.[restore]'                                          # 2.
# 3. download the pretrained DRUNet linked from github.com/emidan19/deep-tempest/tree/main/end-to-end
# ("pre-trained model") and save it as checkpoints/deep_tempest_drunet.pth
rephos run -c configs/hackrf_1080p.yaml --set capture.backend=file_replay \
  --set capture.source_path=data/cap_1080p.cf32
# -> runs/hackrf_1080p/03_restore/restored.png
```

No radio yet? Simulate one. `rephos simulate` TMDS-encodes a screen (a generated text screen,
or `--image your_screenshot.png`), models what the HDMI cable leaks at a pixel-clock harmonic and
writes the IQ an SDR would record, with clock error, carrier offset and noise:

```bash
rephos simulate -c configs/demo_restore.yaml     # 1600x900 text screen, 50 MS/s, 3rd harmonic
rephos run      -c configs/demo_restore.yaml     # raster -> stack -> restore
rephos demo     -c configs/demo_restore.yaml     # runs/demo_restore/demo.png, side by side
```

### Colour map (simulation)

One harmonic cannot tell most colours from grey: a colour's TMDS codes land on the same complex
value as some grey. Two harmonics from different `k mod 10` classes (for example 3 and 4) can,
once a test card has calibrated the monitor and cable. `rephos colour-sim` simulates both
captures (4-lane TMDS model: per-pair gain, skew and edge rate, the clock pair, real control
periods), rasters and stacks them coherently, and scores three estimators on a generated UI
screen: a 7-colour brightness-band lookup on one harmonic (the baseline), the calibrated map on
one harmonic, and the calibrated map on two:

```bash
rephos colour-sim --harmonics 3,4 --snr-db 0 --frames 60 --screens 3 --out colour.json
```

Each capture is scaled by its own blanking interval, whose control tokens are identical on every
capture of the same monitor, so a test card taken once applies to later captures. Note that the
map measures whether the three TMDS pairs carry different bytes, so tinted greys (`#E1E1E4`)
count as colour.

The map can also feed the restore network as a third input channel. `rephos train-hint`
fine-tunes two copies of the network, one with the map and one without, on the same simulated
samples, and `rephos eval-hint` reports PSNR and OCR character error rate (CER) per text size
for each (OCR needs `tesseract` and `pip install pytesseract`):

```bash
rephos train-hint --checkpoint checkpoints/deep_tempest_drunet.pth --steps 20000 --workers 6
rephos eval-hint checkpoints/colour_hint/with_map.pth checkpoints/colour_hint/no_map.pth
rephos train-hint --tiny --steps 30 --crop 128   # CPU smoke test, small network
```

Deep-TEMPEST also released its real captures (1600x900 PNGs, R = I, G = Q).
`configs/deep_tempest_dataset.yaml` runs one of them through the same restore stage, which is the
quickest way to see the model work before your own captures are in.

The restore stage reads the network layout from the checkpoint, so a 1-channel (magnitude) or
fine-tuned model loads without config changes. `restore.input` picks what the network sees:
`complex_ref` (one complex frame, how Deep-TEMPEST was trained), `stacked` (magnitude stack, for
1-channel models) or `stacked_phase_ref` (experimental: stack magnitude + reference phase).
Measure CER before trusting any of them on a new SDR: the pretrained model only saw 50 MS/s USRP
captures of 1600x900 screens.

Useful flags: `--set stack.n_frames=20` (override any key), `--force` (ignore cache),
`rephos stage stack -c ...` (run one stage against the previous stage's output).

## How it is put together

* **Stages are pure functions of (input dir + config).** Each writes `runs/<name>/<NN>_<stage>/`
  with its artifacts and a `<stage>_meta.json` sidecar (`stage, version, input_hashes, params,
  timing_s, notes, outputs[sha256]`). Unchanged inputs + config + code = cached no-op.
* **`run_manifest.json`** per invocation: config snapshot + hash, code hash, git SHA, seed, input
  hashes, determinism flag.
* **Hardware behind `CaptureBackend`** (`file_replay` | `soapy` | `rtltcp`). Swapping rigs is a
  config change (gate G5).
* **Frames:** raster writes `(2,H,W)` I/Q `.npy` (complex path) or `(H,W)` magnitude, plus 16-bit
  PNG previews. Stack combines **magnitude** for SNR and carries a **complex single frame**
  (`complex_ref.npy`) forward. The colour path is the exception: it rotates every complex
  frame onto a reference before averaging (`colorize/stack.py`), so phase survives.
* **Determinism:** `stack.n_frames: auto` (latency-budget slider) is live-only and is never cached.
  Pin an integer for replay / CI / eval.

## Expectations (read before buying hardware)

Horizontal resolution is fixed at capture by RF bandwidth. Stacking and restoration raise SNR;
they cannot add horizontal detail that was never captured.

| Device | Bandwidth | px per element @1080p | Realistic result |
|---|---|---|---|
| RTL-SDR | ~2.4 MHz | ~62 | layout / very large text. Develop at 480p |
| HackRF One | ~20 MHz | ~7.4 | layout + large text, medium partial, **not body text** |
| USRP B200mini | ~50 MHz | ~3 | body-text tier (what Deep-TEMPEST used) |

`rephos info` prints this for any config.

## Design defaults

* **Raster path = offline-from-IQ.** Record IQ, raster afterwards: reproducible, works without the
  radio. `raster.method: live` uses the lock and averaging of the live view: it follows the tone of
  the pixel clock, adds the frames up in step and gives one clear picture per recording. Use it for
  real recordings. `raster.method: gr_tempest` is a numpy port of the deep-tempest gr-tempest chain, so
  no GNU Radio install is needed: it measures the real frame period (autocorrelation, refined over
  long baselines), removes the carrier drift per line, resamples band-limited onto the pixel grid
  and locks onto the blanking band. Its measurements land in `sync_meta.json` (`measured`). The
  `builtin` rasterizer assumes exact timing and is for the synthetic sample / CI only.
* **Install = conda `environment.yml` + `pyproject.toml` editable install.**
* **The tiny sample is generated, not committed:** `rephos make-sample` is deterministic (seeded).

## Layout

```
configs/      default (every key), file_replay (CI), poc_rtlsdr_480p, hackrf_1080p,
              demo_restore (simulated capture), deep_tempest_dataset (published captures)
src/rephos/   cli, config, pipeline, io_utils, capture/, raster/, stack/,
              restore/ (DRUNet inference, HDMI simulator, colour-hint training),
              colorize/ (colour physics model, coherent stacking, colour map, metrics),
              classify/ upscale/ report/ datasets/ (placeholders)
              transcribe/  (RESERVED post-G1 hook: semantic.json contract only)
tests/        test_contracts.py, test_file_replay.py, test_gr_tempest.py, test_restore.py,
              test_degrade.py, test_colour.py
scripts/      bootstrap.sh
data/ runs/   gitignored (captures, datasets, checkpoints, run outputs)
```

## Credits

The raster port and the DRUNet loader follow [Deep-TEMPEST](https://github.com/emidan19/deep-tempest)
(Fernández, Martínez, Varela, Musé, Larroca, LADC '24) and
[gr-tempest](https://github.com/git-artes/gr-tempest); the network layout is KAIR's
[UNetRes](https://github.com/cszn/KAIR). Both are reimplemented here, not copied. Pretrained
weights and datasets stay under their authors' terms: download them from the original projects.
