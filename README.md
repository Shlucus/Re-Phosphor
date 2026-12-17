# Re-Phosphor (`rephos`)

**Your HDMI cable is a radio transmitter. Re-Phosphor shows what it is broadcasting, using a
consumer software-defined radio and open-source machine learning.**

Every monitor cable leaks a faint radio copy of the screen. This has been public knowledge since
Wim van Eck's 1985 paper (the wider field is called TEMPEST), yet testing for it usually means lab
receivers and test contracts costing tens of thousands. Re-Phosphor is an open-source tool that
measures that leak with consumer SDRs such as the HackRF, then uses frame stacking and deep
learning to reconstruct the screen. A coarse colour map, built from several harmonics of the
signal, is in development. The aim is simple: let security teams and researchers check their own
exposure for a few hundred dollars.

<!-- Demo: side-by-side video (real screen | reconstruction as frames stack) goes here. -->
> 🎬 *Side-by-side demo video coming soon.*

```
capture -> raster -> stack -> restore -> classify -> colorize -> upscale -> report
   ✅        ✅        ✅        ✅      -------------- Phase D --------------
```

## Responsible use

Re-Phosphor is a tool to **measure, assess and audit** electromagnetic leakage. It is not a
surveillance tool.

> ### ⚠️ Legal / scope (non-negotiable)
> Capture **only** equipment you own, or assets explicitly in scope under a **written-authorized**
> engagement. Through-wall capture, or capturing any screen that is not yours or in scope, is
> **interception** and is illegal in most jurisdictions (e.g. Canada Criminal Code s.184, US
> 18 U.S.C. §2511). This notice is also written into every capture sidecar and run manifest, and
> will be in the report footer.

Good practice for an assessment:

* Test on your own or authorised equipment, in a space you control.
* Record what you tested (display, cable, resolution, distance, antenna) so results can be
  reproduced and compared after mitigation.
* Use the results to fix the leak (see [Reducing leakage](#reducing-leakage)), not to read
  anyone else's screen.

## Colour map (in development)

HDMI sends red, green and blue on three separate wire pairs, but an SDR hears them mixed into one
signal. Recovering true colour per pixel is beyond consumer radios. What Re-Phosphor aims for
instead is a **coarse colour map**: a picture of *where* the colour is on screen (title bars,
panels, buttons, highlighted text) with a best guess at *which* colour it is.

How it is planned to work:

1. **Capture two or more harmonics** of the pixel clock, either one after another on a static
   screen or with two radios at once. Grey and coloured regions behave differently across
   harmonics, which a single harmonic cannot show.
2. **Keep the phase.** Frames are stacked coherently (complex values, not just magnitude), and
   each radio is phase-referenced to neutral regions of the same frame, so radios with separate
   clocks can still be combined.
3. **Calibrate per target** with a short test card that shows known greys and colours, so the
   map knows what "neutral" looks like for that display, cable and antenna.
4. **Guess the hue from a palette prior.** Desktop apps use a small set of theme colours. Each
   candidate colour is run through a model of the HDMI encoding and matched against what was
   measured.
5. **Feed the map to the restore model** as an extra input, so it can sharpen text on coloured
   backgrounds as well as tint the output.

What to expect:

* **Region-level, not text-level.** Large flat areas come out best. Coloured text, thin lines and
  photos are much harder, and photos may not work at all.
* **Better radios give sharper maps.** It is designed to work across SDRs: an RTL-SDR may only
  show large panels and title bars, while a HackRF-class radio is expected to reach button size.
  These are estimates until measured on real captures.
* **Set the source to full-range RGB.** YCbCr output modes change how colours are encoded and
  will confuse the map.
* Some colour pairs leak almost identically at a given harmonic, and white areas to the right of
  a coloured element can read as slightly off-white. Using more harmonics reduces both.

The colour map extends published work on HDMI colour classification by Erdeljan & Kuhn and on
colour reconstruction by De Meulemeester et al. (see [Prior work](#prior-work-and-credits)),
adapted to sub-pixel-rate consumer radios.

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
rtl_sdr -f 402.8e6 -s 2.4e6 -n 24000000 data/cap_480p.cu8
rephos run -c configs/poc_rtlsdr_480p.yaml --set capture.backend=file_replay \
  --set capture.source_path=data/cap_480p.cu8 --set stack.n_frames=60
cat runs/poc_rtlsdr_480p/01_raster/sync_meta.json   # measured refresh rate, carrier offset, lock
```

## Restore with the pretrained Deep-TEMPEST model

```bash
# 1. install torch with the command pytorch.org gives for your CUDA version (CPU also works)
pip install -e '.[restore]'                                          # 2.
# 3. download the pretrained DRUNet linked from github.com/emidan19/deep-tempest/tree/main/end-to-end
# ("pre-trained model") and save it as checkpoints/deep_tempest_drunet.pth
rephos run -c configs/hackrf_1080p.yaml --set capture.backend=file_replay \
  --set capture.source_path=data/cap_1080p.cf32 --set stack.n_frames=30
# -> runs/hackrf_1080p/03_restore/restored.png
```

No radio yet? Deep-TEMPEST also released its real captures (1600x900 PNGs, R = I, G = Q).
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
  (`complex_ref.npy`) forward. Complex frames are never averaged (not phase-coherent).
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
  radio. `raster.method: gr_tempest` is a numpy port of the deep-tempest gr-tempest chain, so
  no GNU Radio install is needed: it measures the real frame period (autocorrelation, refined over
  long baselines), removes the carrier drift per line, resamples band-limited onto the pixel grid
  and locks onto the blanking band. Its measurements land in `sync_meta.json` (`measured`). The
  `builtin` rasterizer assumes exact timing and is for the synthetic sample / CI only.
* **Install = conda `environment.yml` + `pyproject.toml` editable install.**
* **The tiny sample is generated, not committed:** `rephos make-sample` is deterministic (seeded).

## Layout

```
configs/      default (every key), file_replay (CI), poc_rtlsdr_480p, hackrf_1080p,
              deep_tempest_dataset (pretrained model on the published captures)
src/rephos/   cli, config, pipeline, io_utils, capture/, raster/, stack/,
              restore/ (DRUNet inference), classify/ colorize/ upscale/ report/ datasets/
              (placeholders)
              transcribe/  (RESERVED post-G1 hook: semantic.json contract only)
tests/        test_contracts.py, test_file_replay.py, test_gr_tempest.py, test_restore.py
scripts/      bootstrap.sh
data/ runs/   gitignored (captures, datasets, checkpoints, run outputs)
```

## Reducing leakage

If a test shows your setup leaks readable content, these measures help. Re-test after each change
to see what it actually bought you.

* **Shielded, good-quality cables.** Cheap or damaged HDMI cables with poor shielding radiate far
  more. Keep runs short and replace cables with loose or bent connectors.
* **Ferrite chokes** on the video cable near both ends reduce common-mode currents, a main source
  of radiation.
* **Distance and walls.** Signal strength falls quickly with distance. Keep sensitive displays
  away from shared walls, windows and public areas.
* **DisplayPort instead of HDMI/DVI.** DisplayPort scrambles pixel data, which defeats the simple
  techniques used here. It is not immune: Erdeljan & Kuhn have shown attacks on it with lab
  equipment.
* **Colour and font choices.** Kuhn showed that the leak depends strongly on the exact
  foreground/background RGB values, because TMDS encodes each byte non-linearly. Some colour pairs
  give minimal signal contrast, and randomising the least significant RGB bits makes text much
  harder to recover by averaging ([Kuhn, PET 2004](https://www.cl.cam.ac.uk/~mgk25/pet2004-fpd.pdf)).
  Older work on filtered "Soft Tempest" fonts makes the same point for analog video.
* **Certified hardware** (e.g. TEMPEST / SDIP-27 zoned equipment) where the risk justifies the cost.

## Prior work and credits

Re-Phosphor builds on decades of published research:

* W. van Eck, "Electromagnetic radiation from video display units: an eavesdropping risk?",
  Computers & Security, 1985.
* M. G. Kuhn, "Electromagnetic eavesdropping risks of flat-panel displays", PET 2004.
  [PDF](https://www.cl.cam.ac.uk/~mgk25/pet2004-fpd.pdf)
* D. Erdeljan & M. G. Kuhn, "Benefits of coherent demodulation for eavesdropping on HDMI
  emissions", EMC Europe 2024. [PDF](https://www.cl.cam.ac.uk/~mgk25/emc2024-coherent-demodulation.pdf)
* D. Erdeljan & M. G. Kuhn, "Multiband pixel colour classification from HDMI emissions",
  EMC Europe 2025. [PDF](https://www.cl.cam.ac.uk/~mgk25/emc2025-hdmi-classification.pdf)
* P. De Meulemeester, B. Scheers, G. Vandenbosch, "A quantitative approach to eavesdrop video
  display systems exploiting multiple electromagnetic leakage channels", IEEE Trans. EMC, 2019.
* P. De Meulemeester, B. Scheers, G. Vandenbosch, "Reconstructing video images in color exploiting
  compromising video emanations", EMC Europe 2020.
* [Deep-TEMPEST](https://github.com/emidan19/deep-tempest) (Fernández, Martínez, Varela, Musé,
  Larroca, LADC '24) and [gr-tempest](https://github.com/git-artes/gr-tempest).

The raster port and the DRUNet loader follow Deep-TEMPEST and gr-tempest; the network layout is
KAIR's [UNetRes](https://github.com/cszn/KAIR). Both are reimplemented here, not copied. Pretrained
weights and datasets stay under their authors' terms: download them from the original projects.
