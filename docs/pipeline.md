# Recordings and restoring

Besides the live view there is an offline pipeline. It works on recordings, stores every step on disk
and gives the same result every time.

```
capture -> raster -> stack -> restore
```

| Stage | What it does |
|---|---|
| capture | reads a recording, or records through SoapySDR |
| raster | measures the real frame rate, removes the radio's drift and cuts the signal into frames |
| stack | aligns and averages the frames, leaves out outliers, restarts when the screen changes |
| restore | runs a neural network on the result (optional) |

## First run, without a radio

```bash
pip install -e '.[dev]'
rephos make-sample                          # a small synthetic recording
rephos run  -c configs/file_replay.yaml     # results in runs/file_replay/
rephos info -c configs/hackrf_1080p.yaml    # how much detail a setup can give, before you record
```

Unchanged stages are skipped the second time. `--force` runs them anyway, `--set stack.n_frames=20`
changes any setting, and `rephos stage stack -c ...` runs a single stage.

## Your own recording

A file from `rtl_sdr` works as it is:

```bash
rtl_sdr -f 403e6 -s 2.4e6 -n 24000000 data/cap_480p.cu8
rephos run -c configs/poc_rtlsdr_480p.yaml --set capture.backend=file_replay \
  --set capture.source_path=data/cap_480p.cu8 --set capture.duration_s=null
cat runs/poc_rtlsdr_480p/01_raster/sync_meta.json   # measured refresh rate, averaging, lock
```

`capture.center_freq_hz` must be the frequency the radio was tuned to, and `target` the mode of the
screen. The picture is `02_stack/stacked.png`. With a faint leak a longer recording gives a clearer one.

`raster.method` picks how the frames are found:

| Method | Use it for |
|---|---|
| `live` | real recordings: the lock and averaging of the live view, one clear picture per recording |
| `gr_tempest` | strong or simulated recordings: single frames with their phase, which the Deep-TEMPEST model expects |
| `builtin` | simulated recordings and quick tests |
| `import_frames` | frames another tool has already cut |

Start from `configs/default.yaml`, which has every setting with its default.

## Simulated recordings

`rephos simulate` encodes a screen the way HDMI does, models what the cable leaks at one multiple of the
pixel clock, and writes what a radio would record, with clock error, drift and noise:

```bash
rephos simulate -c configs/demo_restore.yaml     # or --image your_screenshot.png
rephos run      -c configs/demo_restore.yaml     # needs the restore model below
rephos demo     -c configs/demo_restore.yaml     # runs/demo_restore/demo.png, side by side
```

## Restore with the Deep-TEMPEST model

1. Install PyTorch with the command pytorch.org gives for your system, then `pip install -e '.[restore]'`.
2. Download the pretrained model linked from
   [Deep-TEMPEST](https://github.com/emidan19/deep-tempest/tree/main/end-to-end) and save it as
   `checkpoints/deep_tempest_drunet.pth`.
3. Run:

```bash
rephos run -c configs/hackrf_1080p.yaml --set capture.backend=file_replay \
  --set capture.source_path=data/cap_1080p.cf32
# runs/hackrf_1080p/03_restore/restored.png
```

The model was trained on 1600x900 screens recorded at 50 MHz. Check its output against a known page
before you trust it on another radio: a network can write letters that were never there.
`configs/deep_tempest_dataset.yaml` runs it on the recordings Deep-TEMPEST published.

`restore.input` picks what the network sees: `complex_ref` (one frame, as the model was trained),
`stacked` (averaged strength, for models with one input channel) or `stacked_phase_ref` (experimental).

## Color map (simulated)

`rephos colour-sim` simulates two frequencies, builds the color map and scores it against the real
screen:

```bash
rephos colour-sim --harmonics 3,4 --snr-db 0 --frames 60 --screens 3 --out colour.json
```

`rephos train-hint` trains the restore network twice, with and without the map as an extra input, and
`rephos eval-hint` compares them on image quality and on character errors per text size (which needs
`tesseract` and `pip install -e '.[ocr]'`):

```bash
rephos train-hint --checkpoint checkpoints/deep_tempest_drunet.pth --steps 20000 --workers 6
rephos eval-hint checkpoints/colour_hint/with_map.pth checkpoints/colour_hint/no_map.pth
```

## What gets written

Each stage writes `runs/<name>/<NN>_<stage>/` with its results and a `<stage>_meta.json`: version,
settings, timing, and SHA-256 hashes of what went in and came out. `run_manifest.json` holds the settings,
code version, seed and input hashes of the whole run. Recordings, models and results are ignored by Git.
