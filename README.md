# Re-Phosphor (`rephos`)

Reconstruct what is on a monitor from the unintended electromagnetic emanations of its HDMI cable
(TEMPEST / van Eck), captured with a software-defined radio, then clean the noisy raster into a
readable image. Sits downstream of gr-tempest / TempestSDR and extends the open Deep-TEMPEST work.

```
capture -> raster -> stack -> restore -> classify -> colorize -> upscale -> report
   ✅        ✅        ✅      Phase B    -------------- Phase D --------------
```

> ## ⚠️ Legal / scope (non-negotiable)
> Capture **only** equipment you own, or assets explicitly in scope under a **written-authorized**
> engagement. Through-wall capture, or capturing any screen that is not yours or in scope, is
> **interception** and is illegal in most jurisdictions (e.g. Canada Criminal Code s.184, US
> 18 U.S.C. §2511). This notice is also written into every capture sidecar and run manifest, and
> will be in the report footer.

## Status: Phase A (no-radio vertical slice)

Built: config schema, CLI, stage orchestrator with hash-checked caching, SHA-256 sidecars + run
manifest, `FileReplayBackend`, a deterministic synthetic IQ sample, an offline raster adapter, and
the stack stage (ECC align, sigma-clip, latency budget, early-stop, scene-change reset).
Not built yet, by design: restore (Phase B), classify/colorize/upscale/report (Phase D),
`RtlTcpBackend` (Phase E). `SoapyBackend` is written but untested on hardware (Phase C).
The spec is [`TEMPEST_RECON_ROADMAP.md`](TEMPEST_RECON_ROADMAP.md) (v1.5, authoritative); start
with [`HANDOFF.md`](HANDOFF.md).

## Quick start (no radio)

```bash
conda env create -f environment.yml && conda activate rephosphor   # or: pip install -e .[dev]
rephos make-sample                          # data/samples/tiny.cf32 (deterministic, ~0.5 MB)
rephos run  -c configs/file_replay.yaml     # capture -> raster -> stack, outputs in runs/file_replay/
rephos run  -c configs/file_replay.yaml     # second run: every stage "cached"
rephos info -c configs/hackrf_1080p.yaml    # resolution math BEFORE you capture
pytest
```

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

## Assumptions taken for open decisions (roadmap §13, confirm or overrule)

1. **Raster path = offline-from-IQ** (13.2). Record IQ, raster afterwards: reproducible, works
   without the radio. A naive `builtin` rasterizer exists for the synthetic sample/CI only; real
   captures go through deep-tempest's gr-tempest fork (`raster.method: gr_tempest`, Phase B).
2. **Packaging = conda `environment.yml` + `pyproject.toml` editable install** (13.3).
3. **Classifier apps** (13.4): placeholder `[vscode, terminal, browser]` until Phase D.
4. **Tiny sample is generated, not committed:** `rephos make-sample` is deterministic (seeded), so
   the repo stays light. Tests generate their own copy.
5. **Repo visibility:** the roadmap recommends a *private* repo. Check yours.

## Layout

```
configs/      default (every key), file_replay (CI), poc_rtlsdr_480p, hackrf_1080p
src/rephos/   cli, config, pipeline, io_utils, capture/, raster/, stack/,
              restore/ classify/ colorize/ upscale/ report/ datasets/  (placeholders)
              transcribe/  (RESERVED post-G1 hook: semantic.json contract only)
tests/        test_contracts.py, test_file_replay.py
vault/        Obsidian lab notebook: captures/, experiments/, decisions/, templates/
scripts/      bootstrap.sh
data/ runs/   gitignored (captures, datasets, checkpoints, run outputs)
```
