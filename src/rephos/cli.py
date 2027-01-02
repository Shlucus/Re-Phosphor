"""`rephos` CLI.

    rephos run      --config configs/file_replay.yaml [--force] [--set stack.n_frames=20]
    rephos stage    stack --config configs/file_replay.yaml
    rephos info     --config configs/hackrf_1080p.yaml      # resolution math before capture
    rephos validate --config configs/default.yaml
    rephos make-sample [--out data/samples/tiny.cf32]
    rephos hash     <file>
    rephos colour-screens --resolution 800x600 --out colour_screens   # real colour test set
    rephos                                               # find a screen, show it, follow it
    rephos scan                                          # list the screens within reach
    rephos live     --freq 320.2e6 --mode 1920x1080@60   # live view on a given frequency
    rephos live     --file rec.cu8 --mode 800x600@60 --fast --restore foldnet.pt --mp4 out.mp4
    rephos train-fold --out checkpoints/foldnet.pt       # train the live-view restore model
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

if sys.argv[1:2] in ([], ["live"]):
    # the live view does many small sums, where the maths library's own threads only spin. They are
    # set up when numpy is first imported
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from rephos import LEGAL_NOTICE, STAGES, __version__  # noqa: E402

# what only one command needs is imported there: the live view should be up at once


def _overrides(pairs: list[str]) -> dict:
    import yaml

    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        if not _:
            raise SystemExit(f"--set expects key=value, got {p!r}")
        out[k] = yaml.safe_load(v)
    return out


def _cfg(args):
    from rephos.config import load_config

    return load_config(args.config, _overrides(args.set))


def cmd_run(args) -> int:
    from rephos.pipeline import Pipeline

    m = Pipeline(_cfg(args)).run(force=args.force)
    print(json.dumps({s["stage"]: s["status"] for s in m["stages"]}))
    return 0


def cmd_stage(args) -> int:
    from rephos.pipeline import Pipeline

    Pipeline(_cfg(args)).run(stages=[args.name], force=args.force)
    return 0


def cmd_info(args) -> int:
    from rephos.capture.resolution import resolution_report

    cfg = _cfg(args)
    r = resolution_report(cfg)
    print(f"target            {cfg.target.resolution[0]}x{cfg.target.resolution[1]}"
          f" @ {cfg.target.refresh_hz} Hz, pixel clock {r.pixel_clock_hz/1e6:.3f} MHz")
    print(f"line rate         {r.line_rate_hz/1e3:.2f} kHz")
    print(f"sample rate       {r.sample_rate_sps/1e6:.3f} Msps")
    print(f"samples / line    {r.samples_per_line:.1f}")
    print(f"px / element      {r.px_per_element:.1f}   -> {r.tier}")
    print(f"center freq       {r.center_freq_hz/1e6:.3f} MHz (harmonic {r.harmonic})")
    for w in r.warnings + cfg.warnings():
        print(f"WARNING: {w}")
    print(f"\n{LEGAL_NOTICE}")
    return 0


def cmd_validate(args) -> int:
    cfg = _cfg(args)
    for w in cfg.warnings():
        print(f"WARNING: {w}")
    print(f"OK: {args.config} (deterministic={cfg.deterministic})")
    return 0


def cmd_make_sample(args) -> int:
    from rephos.capture.synthetic import make_tiny_sample

    scenes = [int(x) for x in args.scene_changes.split(",")] if args.scene_changes else None
    make_tiny_sample(Path(args.out), seed=args.seed, snr_db=args.snr_db, scene_changes=scenes)
    from rephos.io_utils import sha256_file

    print(f"wrote {args.out} sha256={sha256_file(args.out)}")
    return 0


def cmd_simulate(args) -> int:
    import numpy as np
    from PIL import Image

    from rephos.restore.degrade import EmanationParams, simulate_capture, text_screen, write_capture

    cfg = _cfg(args)
    t = cfg.target
    if args.image:
        img = Image.open(args.image).convert("L").resize(t.resolution, Image.LANCZOS)
        img = np.asarray(img, np.uint8)
    else:
        img = text_screen(t, seed=args.seed, dark=args.dark)
    p = EmanationParams(harmonic=cfg.capture.harmonic, sample_rate_sps=cfg.capture.sample_rate_sps,
                        snr_db=args.snr_db, clock_ppm=args.clock_ppm, seed=args.seed)
    iq = simulate_capture(img, t, args.frames, p)
    out = Path(args.out or cfg.capture.source_path or "data/samples/sim.cf32")
    write_capture(out, img, iq, {"generator": "rephos.restore.degrade", "frames": args.frames,
                                 "snr_db": args.snr_db, "clock_ppm": args.clock_ppm,
                                 "harmonic": p.harmonic, "sample_rate_sps": p.sample_rate_sps,
                                 "seed": args.seed, "image": args.image})
    print(f"wrote {out} ({len(iq)} samples) + {out.with_suffix('.gt.png')}")
    return 0


def cmd_demo(args) -> int:
    from rephos.demo import montage

    cfg = _cfg(args)
    orig = args.original
    if orig is None and cfg.capture.source_path:
        orig = Path(cfg.capture.source_path).with_suffix(".gt.png")
    crop = tuple(int(v) for v in args.crop.split("x")) if args.crop else None
    print(f"wrote {montage(cfg, orig, crop)}")
    return 0


def cmd_colour_sim(args) -> int:
    from rephos.colorize.evaluate import ColourSimSpec, run_colour_sim

    kw = {"harmonics": tuple(int(k) for k in args.harmonics.split(",")),
          "n_frames": args.frames, "snr_db": args.snr_db, "sample_rate_sps": args.sample_rate,
          "lanes": args.lanes}
    if args.resolution:
        w, h, ht, vt = (int(v) for v in args.resolution.split(","))
        kw |= {"resolution": (w, h), "h_total": ht, "v_total": vt}
    rows = []
    for seed in range(args.seed, args.seed + args.screens):
        r = run_colour_sim(ColourSimSpec(seed=seed, **kw), log=lambda *_: None)
        if args.image_dir:
            from rephos.colorize.evaluate import montage

            Path(args.image_dir).mkdir(parents=True, exist_ok=True)
            montage(r, Path(args.image_dir) / f"colour_sim_{seed}.png")
        rows.append({k: v for k, v in r.items() if not k.startswith("_")})
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "spec"}), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
    return 0


def cmd_colour_screens(args) -> int:
    from PIL import Image

    from rephos.colorize.screens import THEMES, calibration_patches, patch_card, ui_screen

    w, h = (int(v) for v in args.resolution.lower().split("x"))
    out = Path(args.out)
    (out / "screens").mkdir(parents=True, exist_ok=True)
    man = {"W": w, "H": h, "screens": []}
    for i in range(args.cards):
        c = calibration_patches(seed=10 + i, n=72)
        Image.fromarray(patch_card(c, w, h)).save(out / "screens" / f"card_{i}.png")
        man["screens"].append({"name": f"card_{i}", "kind": "card", "cols": 8, "rows": 10,
                               "patches": c.tolist()})
    for i, t in enumerate(THEMES):
        Image.fromarray(ui_screen(t, w, h, seed=i)).save(out / "screens" / f"ui_{i:02d}.png")
        man["screens"].append({"name": f"ui_{i:02d}", "kind": "ui", "theme": t.name,
                               "colours": t.colours.tolist()})
    (out / "manifest.json").write_text(json.dumps(man))
    print(f"wrote {len(man['screens'])} screens + manifest.json to {out}")
    return 0


def cmd_train_hint(args) -> int:
    from rephos.restore.colour_hint import HintSimSpec
    from rephos.restore.train import TrainSpec, train

    for use_map in ((True, False) if args.arm == "both" else (args.arm == "map",)):
        spec = TrainSpec(use_map=use_map, steps=args.steps, batch=args.batch, crop=args.crop,
                         lr=args.lr, seed=args.seed, workers=args.workers,
                         checkpoint=args.checkpoint, tiny=args.tiny, device=args.device)
        print(f"wrote {train(spec, HintSimSpec(), Path(args.out))}")
    return 0


def cmd_eval_hint(args) -> int:

    from rephos.restore.colour_hint import HintSimSpec
    from rephos.restore.train import evaluate

    seeds = range(10_000_000, 10_000_000 + args.screens)  # disjoint from training seeds
    for ckpt in args.checkpoints:
        for use_map in (True, False):
            if not use_map or "no_map" not in Path(ckpt).name:
                print(json.dumps(evaluate(Path(ckpt), HintSimSpec(), seeds, use_map,
                                          args.device)), flush=True)
    return 0


def cmd_hash(args) -> int:
    from rephos.io_utils import sha256_file

    print(f"{sha256_file(args.file)}  {args.file}")
    return 0


def _finder(args, which: str | None = None):
    from rephos.live.mode import lookup
    from rephos.live.radio import Recordings, open_radio

    if args.recordings:
        files = dict(_at_freq(p) for p in args.recordings)
        radio = Recordings(args.rate or 2.5e6, files, realtime=not args.fast)
    else:
        radio = open_radio(which or args.radio or "auto", args.rate, device=args.device, ppm=args.ppm)
    from rephos.live.scan import Finder  # last: a radio takes a while to start, these load meanwhile

    return Finder(radio, {args.mode: lookup(args.mode)} if args.mode else None, gain_db=args.gain,
                  low_hz=args.low, high_hz=args.high)


def _hz(text: str) -> float:
    """A frequency from the command line. Nothing leaks below 1 MHz: that was meant in MHz."""
    hz = float(text)
    if hz < 1e6:
        raise argparse.ArgumentTypeError(f"{text} Hz is too low. For {text} MHz type {text}e6")
    return hz


def _at_freq(text: str) -> tuple[float, str]:
    freq, _, path = text.partition("=")
    if not path:
        raise ValueError(f"--recordings expects FREQ_HZ=FILE.cu8, got {text!r}")
    return float(freq), path


def cmd_scan(args) -> int:
    from rephos.live.auto import describe, previews

    print(LEGAL_NOTICE)
    finder = _finder(args)
    try:
        finder.log = lambda m: (sys.stderr.write(f"\r{m:70s}"), sys.stderr.flush())
        screens = finder.sweep(everything=args.all)
        for s in screens:
            finder.survey(s)
        sys.stderr.write("\n")
        for i, s in enumerate(screens, 1):
            print(f"{i}  {describe(s)}")
        if not screens:
            print("no screen found")
        if args.pictures and screens:
            from PIL import Image

            out = Path(args.pictures)
            out.mkdir(parents=True, exist_ok=True)
            for i, (s, g) in enumerate(zip(screens, previews(finder, screens), strict=True), 1):
                size = (640, round(640 * s.timing.height / s.timing.width))
                Image.fromarray(g).resize(size, Image.BOX).save(out / f"screen_{i}.png")
            print(f"pictures in {out}")
    finally:
        finder.radio.close()
    return 0


def _start(window, args, problem: str = ""):
    """The pages before the first picture: asks for the radio, unless the command line says which.
    The finder with that radio, or None when the window was closed."""
    from rephos.live.start import remember

    pages = window.welcome()
    given = args.radio or args.recordings
    while True:
        which = None if given else pages.choose(problem)
        if not given and which is None:
            return None
        pages.loading("Looking for screens")
        window.tell("starting the radio...")
        try:
            finder = pages.wait(lambda which=which: _finder(args, which))
        except Exception as e:               # each radio library has its own ways to say no
            if given:
                raise
            problem = str(e)
            continue
        if not window.alive:
            finder.radio.close()
            return None
        if which:
            remember(which)
        return finder


def _every(args, files: bool) -> float:
    """Seconds between two pictures. 0: each as soon as it is there, which is for eyes, not for files:
    a video needs a steady rate, and nobody needs a .png written ten times a second."""
    if args.every:
        return args.every
    return 0.25 if files or args.no_window or args.viewer != "tk" else 0.0


def _live_auto(args) -> int:
    from importlib import import_module
    from threading import Thread

    from rephos.live.io import FfplaySink, Mp4Sink, PngSink, TkSink
    from rephos.live.radio import RadioStopped

    print(LEGAL_NOTICE)
    if args.screen is not None and args.screen < 1:
        raise ValueError("--screen counts from 1")
    finder, sinks, problem = None, [], ""
    every = _every(args, bool(args.png or args.mp4))
    try:
        vw, vh = args.view_width, round(args.view_width * 9 / 16)
        if not args.no_window:
            sinks.append(TkSink(vw, vh, sidebar=not args.no_sidebar) if args.viewer == "tk"
                         else FfplaySink(vw, vh))
        # the maths libraries take a second or so on a small computer: they load behind the window,
        # while a radio is chosen and started
        Thread(target=import_module, args=("rephos.live.auto",), daemon=True).start()
        asks = bool(sinks) and args.viewer == "tk"
        if args.png:
            sinks.append(PngSink(args.png, scale_w=vw, scale_h=vh))
        if args.mp4:
            sinks.append(Mp4Sink(args.mp4, fps=1.0 / every, scale_w=vw, scale_h=vh))
        while True:
            finder = _start(sinks[0], args, problem) if asks else _finder(args)
            if finder is None:
                return 0                     # window closed
            from rephos.live.auto import run_auto
            from rephos.live.run import LiveConfig

            base = LiveConfig(refresh_s=every, crop=not args.no_crop)
            try:
                run_auto(finder, sinks, base, max_s=args.max_memory, max_seconds=args.seconds,
                         pick=args.screen, everything=args.all, first=not args.full_search)
                break
            except RadioStopped as e:
                if not asks or args.radio or args.recordings:
                    raise
                problem = str(e)             # back to the page that asks for a radio
                finder.radio.close()
                finder = None
    except KeyboardInterrupt:
        pass
    finally:
        if finder is not None:
            finder.radio.close()
        for s in sinks:
            s.close()
    return 0


def _named_radio(args) -> str | None:
    """For --freq: the radio asked for, or the first one found. None: an RTL-SDR read by rtl_sdr."""
    from rephos.live.radio import find_radios

    if args.radio in (None, "auto"):
        if shutil.which("rtl_sdr"):
            return None
        found = find_radios()
        return found[0].which if found else None
    return args.radio


def cmd_live(args) -> int:
    if args.freq is None and not args.file:
        if args.restore or args.envelope:
            raise ValueError("--restore and --envelope need --freq (Hz) and --mode")
        return _live_auto(args)

    from rephos.live import LiveConfig, run_live
    from rephos.live.auto import run_fixed
    from rephos.live.io import FfplaySink, FileSource, Mp4Sink, PngSink, RtlSdrSource, TkSink
    from rephos.live.mode import lookup
    from rephos.live.radio import kind_of, open_radio

    which = None if args.file else _named_radio(args)
    kind = kind_of(which or "rtl")
    own_rate = args.rate is None
    args.rate = args.rate or kind.start_rate()
    args.gain = kind.start_gain_db if args.gain is None else args.gain
    # the target's timing: a named mode, with any explicit value overriding it
    base = lookup(args.mode) if args.mode else None
    t = {k: getattr(args, k) if getattr(args, k) is not None else
         (getattr(base, k) if base else None)
         for k in ("width", "height", "h_total", "v_total")}
    refresh = args.refresh if args.refresh is not None else (base.refresh_hz if base else None)
    missing = [k for k, v in {**t, "refresh": refresh}.items() if v is None]
    if missing:
        raise ValueError("say what the target is sending: --mode WxH@HZ (e.g. 1920x1080@60), "
                         f"or all of --width --height --h-total --v-total --refresh "
                         f"(missing {', '.join(missing)})")
    # adding up in step needs the tuned frequency; the restore model was taught on strengths
    envelope = args.envelope or bool(args.restore) or args.freq is None
    every = _every(args, bool(args.png or args.mp4 or envelope))
    px = args.pixel_clock or t["h_total"] * t["v_total"] * refresh
    cfg = LiveConfig(rate_sps=args.rate, pixel_clock_hz=px, width=t["width"],
                     height=t["height"], h_total=t["h_total"], v_total=t["v_total"],
                     memory_s=args.memory, max_memory_s=args.max_memory or 3.0,
                     refresh_s=every, crop=not args.no_crop,
                     adaptive=not args.no_adaptive, smooth_rows=args.smooth, ets=args.ets,
                     fold_budget=args.fold_budget, deinterfere=args.deinterfere)
    if args.file and args.freq is None and not (args.envelope or args.restore):
        print("note: say with --freq what the recording was tuned to, and weak leaks show too")

    def open_source(freq_hz, gain_db, rate=args.rate):
        if args.file:
            return FileSource(args.file, args.rate, realtime=not args.fast, loop=args.loop)
        if which is None:
            return RtlSdrSource(freq_hz, rate, gain_db, device=args.device, ppm=args.ppm)
        radio = open_radio(which, rate, device=args.device, ppm=args.ppm)
        try:
            radio.tune(freq_hz, gain_db)
        except BaseException:
            radio.close()
            raise
        return radio

    if args.gain is None and not args.file:          # as much as it takes without being overloaded
        from rephos.live.scan import tune_clear

        radio = open_radio(which, args.rate)
        try:
            args.gain = tune_clear(radio, args.freq, radio.max_gain_db)[1]
        finally:
            radio.close()

    # square screen pixels: the window keeps the screen's (or the whole raster's) shape
    vh = round(args.view_width * (cfg.height / cfg.width if cfg.crop else cfg.v_total / cfg.h_total))
    restore = None
    vw = args.view_width
    if args.restore:
        restore = _fold_restorer(args.restore, cfg.width if cfg.crop else cfg.h_total,
                                 args.restore_device)
        vw *= 2                                   # [live | restored]
    sinks = []
    if not args.no_window:
        sinks.append(TkSink(vw, vh, sidebar=not (envelope or args.no_sidebar))
                     if args.viewer == "tk" else FfplaySink(vw, vh))
    if args.png:
        sinks.append(PngSink(args.png, scale_w=vw, scale_h=vh))
    if args.mp4:
        sinks.append(Mp4Sink(args.mp4, fps=1.0 / every, scale_w=vw, scale_h=vh))
    print(f"live: {cfg.width}x{cfg.height} ({cfg.h_total}x{cfg.v_total}) "
          f"px clock {px / 1e6:.4f} MHz, {args.rate / 1e6:.3f} MS/s, "
          f"{f'view every {every:g} s' if every else 'every new view'}. Ctrl+C to stop.")
    try:
        if envelope:
            source = open_source(args.freq, args.gain)
            try:
                run_live(cfg, source, sinks, max_seconds=args.seconds, restore=restore)
            finally:
                source.close()
        else:
            run_fixed(cfg, open_source, sinks, args.freq, None if args.file else args.gain,
                      max_s=args.max_memory or 30.0, max_seconds=args.seconds,
                      rates=() if args.file else kind.lower_rates(args.rate), keep=not own_rate)
    except KeyboardInterrupt:
        pass
    finally:
        for s in sinks:
            s.close()
    return 0


def _fold_restorer(checkpoint: str, width: int, device: str):
    """Callable: K short averages of the cropped live view (K, rows, bins), interference
    already out -> restored content map (rows, width)."""
    import torch

    from rephos.restore.foldnet import load_foldnet, restore_slices

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_foldnet(checkpoint, device)

    def run(slices):
        return restore_slices(model, slices, width / slices.shape[2], width)
    return run


def cmd_train_fold(args) -> int:
    from rephos.restore.foldnet import FoldTrainSpec, train_foldnet

    spec = FoldTrainSpec(steps=args.steps, batch=args.batch, crop=(args.crop_rows, args.crop_bins),
                         slices=args.slices, width=args.width, lr=args.lr, seed=args.seed,
                         threads=args.threads, init=args.init, device=args.device,
                         workers=args.workers, read_weight=args.read_weight, reader=args.reader,
                         reader_steps=args.reader_steps, small_text=args.small_text,
                         pool=args.pool, screens=args.screens,
                         screens_share=args.screens_share,
                         screens_holdout=args.screens_holdout, recordings=args.recordings,
                         recordings_share=args.recordings_share, simple=args.simple,
                         average=args.average)
    train_foldnet(spec, args.out)
    print(f"wrote {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rephos", description="Re-Phosphor TEMPEST reconstruction. "
                                "Without a command: the live view (rephos live)")
    p.add_argument("--version", action="version", version=f"rephos {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def with_cfg(sp):
        sp.add_argument("--config", "-c", required=True)
        sp.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="override a config value, e.g. stack.n_frames=20")
        return sp

    sp = with_cfg(sub.add_parser("run", help="run all enabled stages"))
    sp.add_argument("--force", action="store_true", help="ignore the hash cache")
    sp.set_defaults(fn=cmd_run)

    sp = with_cfg(sub.add_parser("stage", help="run one stage (reads the previous stage's dir)"))
    sp.add_argument("name", choices=STAGES)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(fn=cmd_stage)

    with_cfg(sub.add_parser("info", help="resolution math + capability warnings")).set_defaults(
        fn=cmd_info)
    with_cfg(sub.add_parser("validate", help="validate a config")).set_defaults(fn=cmd_validate)

    sp = sub.add_parser("make-sample", help="write the deterministic tiny synthetic IQ sample")
    sp.add_argument("--out", default="data/samples/tiny.cf32")
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--snr-db", type=float, default=0.0)
    sp.add_argument("--scene-changes", default="", help="comma-separated frame indices")
    sp.set_defaults(fn=cmd_make_sample)

    sp = with_cfg(sub.add_parser(
        "simulate", help="simulate an HDMI emanation capture of a screen (uses target + capture)"))
    sp.add_argument("--image", help="screenshot to transmit (default: generated text screen)")
    sp.add_argument("--out", help="output .cf32 (default: capture.source_path)")
    sp.add_argument("--frames", type=int, default=8)
    sp.add_argument("--snr-db", type=float, default=10.0)
    sp.add_argument("--clock-ppm", type=float, default=120.0, help="monitor clock error")
    sp.add_argument("--dark", action="store_true", help="dark theme text screen")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=cmd_simulate)

    sp = with_cfg(sub.add_parser("demo", help="side-by-side image of a run's stages"))
    sp.add_argument("--original", help="ground-truth screen (default: <source>.gt.png)")
    sp.add_argument("--crop", help="WxH top-left crop, e.g. 800x450")
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("colour-sim", help="score colour-map estimators on simulated captures")
    sp.add_argument("--harmonics", default="3,4")
    sp.add_argument("--frames", type=int, default=60)
    sp.add_argument("--snr-db", type=float, default=0.0, help="per-sample SNR")
    sp.add_argument("--sample-rate", type=float, default=20e6)
    sp.add_argument("--resolution", help="W,H,H_TOTAL,V_TOTAL (default 640,480,800,525)")
    sp.add_argument("--lanes", choices=["random", "equal"], default="random")
    sp.add_argument("--screens", type=int, default=3)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", help="write all results as JSON")
    sp.add_argument("--image-dir", help="write a side-by-side picture per screen here")
    sp.set_defaults(fn=cmd_colour_sim)

    sp = sub.add_parser("colour-screens",
                        help="write calibration cards + themed app screens for a real colour test")
    sp.add_argument("--resolution", default="800x600", help="the target's mode, WxH")
    sp.add_argument("--cards", type=int, default=3)
    sp.add_argument("--out", default="colour_screens")
    sp.set_defaults(fn=cmd_colour_screens)

    sp = sub.add_parser("train-hint", help="fine-tune restore with/without the colour map")
    sp.add_argument("--arm", choices=["both", "map", "no-map"], default="both")
    sp.add_argument("--checkpoint", help="pretrained 2-channel DRUNet (.pth)")
    sp.add_argument("--steps", type=int, default=2000)
    sp.add_argument("--batch", type=int, default=8)
    sp.add_argument("--crop", type=int, default=256)
    sp.add_argument("--lr", type=float, default=1e-4)
    sp.add_argument("--workers", type=int, default=2)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--tiny", action="store_true", help="small network (CPU smoke test)")
    sp.add_argument("--device", default="auto")
    sp.add_argument("--out", default="checkpoints/colour_hint")
    sp.set_defaults(fn=cmd_train_hint)

    sp = sub.add_parser("eval-hint", help="PSNR + per-tier CER of trained hint checkpoints")
    sp.add_argument("checkpoints", nargs="+")
    sp.add_argument("--screens", type=int, default=8)
    sp.add_argument("--device", default="auto")
    sp.set_defaults(fn=cmd_eval_hint)

    def with_radio(sp):
        sp.add_argument("--radio",
                        help="auto (the first one found), rtl, rtl:NUMBER, rtl_tcp://HOST:PORT, "
                             "hackrf or soapy:driver=... Default: the live window asks, else auto")
        sp.add_argument("--recordings", nargs="+", metavar="FREQ_HZ=FILE.cu8",
                        help="recordings at several frequencies in place of a radio")
        sp.add_argument("--rate", type=float,
                        help="sample rate (S/s); default 2.5e6, HackRF 4e6, 8e6 or 16e6, "
                             "as much as this computer can follow")
        sp.add_argument("--gain", type=float,
                        help="gain in dB; default: as high as the signal lets it, but 40 for an RTL-SDR "
                             "with --freq")
        sp.add_argument("--low", type=_hz, default=100e6, help="search from here (Hz)")
        sp.add_argument("--high", type=_hz, default=1000e6, help="search up to here (Hz)")
        sp.add_argument("--all", action="store_true",
                        help="search the rarer video modes too, even when a common one is found")
        sp.add_argument("--device", type=int, default=0, help="RTL-SDR device index")
        sp.add_argument("--ppm", type=int, default=0)

    sp = sub.add_parser("scan", help="list the screens that leak within reach")
    with_radio(sp)
    sp.add_argument("--mode", help="only look for this video mode, e.g. 1920x1080@60")
    sp.add_argument("--pictures", metavar="DIR", help="save a small picture of each screen here")
    sp.add_argument("--fast", action="store_true", help="--recordings: as fast as the host can")
    sp.set_defaults(fn=cmd_scan)

    sp = sub.add_parser("live", help="live view. With nothing else: finds the screen, its mode and "
                                     "the best frequency by itself, and follows it")
    with_radio(sp)
    sp.add_argument("--screen", type=int, metavar="N",
                    help="which screen of the full list to show")
    sp.add_argument("--full-search", action="store_true",
                    help="list every screen in reach before showing one (default: show the first one "
                         "that has a picture)")
    sp.add_argument("--freq", type=_hz, help="stay on this frequency (Hz), e.g. 320.2e6; needs "
                                               "--mode. With --file: what it was tuned to")
    sp.add_argument("--file", help="replay a .cu8 recording instead of the radio")
    sp.add_argument("--envelope", action="store_true",
                    help="average the strength of the signal instead of the waves in step: needs "
                         "a strong leak, always used with --restore")
    sp.add_argument("--mode", help="target video mode, e.g. 1920x1080@60 or 800x600@60 "
                                   "(VESA/CEA timings); the flags below override it")
    sp.add_argument("--width", type=int)
    sp.add_argument("--height", type=int)
    sp.add_argument("--h-total", type=int, help="pixels per line, blanking included")
    sp.add_argument("--v-total", type=int, help="lines per frame, blanking included")
    sp.add_argument("--refresh", type=float, help="target refresh (Hz)")
    sp.add_argument("--pixel-clock", type=float, help="Hz; default h_total*v_total*refresh")
    sp.add_argument("--memory", type=float, default=0.5,
                    help="with --envelope: averaging memory (s) with --no-adaptive")
    sp.add_argument("--max-memory", type=float,
                    help="longest average (s) where the screen stays still (default 30, 120 "
                         "for a faint picture, with --envelope 3). Longer = cleaner "
                         "still test screens, but a change too faint to detect can linger "
                         "this long")
    sp.add_argument("--every", type=float,
                    help="seconds between two pictures (default: every new one in the window, 0.25 "
                         "for files and --envelope)")
    sp.add_argument("--no-adaptive", action="store_true",
                    help="with --envelope: one --memory average everywhere (default: average "
                         "still areas for as long as they stay still, follow changed areas at once)")
    sp.add_argument("--ets", type=int,
                    help="with --envelope: bins per sample (sub-sample detail on still content); "
                         "default: as many as the sample rate and this CPU allow, up to 4. 1 = off")
    sp.add_argument("--fold-budget", type=float, default=0.35,
                    help="auto --ets: largest share of one CPU core the fold + view may use")
    sp.add_argument("--smooth", type=int,
                    help="average N neighbouring lines (default: from pixels per sample)")
    sp.add_argument("--seconds", type=float, help="stop after this long")
    sp.add_argument("--no-crop", action="store_true", help="show the whole raster + blanking")
    sp.add_argument("--no-window", action="store_true", help="no window (e.g. --png only)")
    sp.add_argument("--from-icon", action="store_true", help=argparse.SUPPRESS)
    sp.add_argument("--no-sidebar", action="store_true",
                    help="only the picture, without the radio graph and the controls beside it "
                         "(Tab hides and shows them)")
    sp.add_argument("--viewer", choices=["tk", "ffplay"], default="tk", help="window backend")
    sp.add_argument("--png", help="also rewrite this PNG every refresh")
    sp.add_argument("--view-width", type=int, default=800, help="window width (px)")
    sp.add_argument("--deinterfere", action="store_true",
                    help="notch frame-locked interference stripes out of the view (always on "
                         "for --restore)")
    sp.add_argument("--mp4", help="also record the views to this .mp4 (needs ffmpeg)")
    sp.add_argument("--restore", metavar="CKPT",
                    help="FoldNet checkpoint (rephos train-fold): show [live | restored]")
    sp.add_argument("--restore-device", default="auto", help="cpu, cuda or auto")
    sp.add_argument("--fast", action="store_true",
                    help="--file: read as fast as the host can (views stay on recording time)")
    sp.add_argument("--loop", action="store_true", help="--file: loop forever")
    sp.set_defaults(fn=cmd_live)

    sp = sub.add_parser("train-fold", help="train the live-view restore model (FoldNet) "
                                           "on simulated folds")
    sp.add_argument("--out", default="checkpoints/foldnet.pt")
    sp.add_argument("--steps", type=int, default=8000)
    sp.add_argument("--batch", type=int, default=8)
    sp.add_argument("--crop-rows", type=int, default=160)
    sp.add_argument("--crop-bins", type=int, default=128)
    sp.add_argument("--slices", type=int, default=4, help="short averages the model sees")
    sp.add_argument("--width", type=int, default=16, help="channels of the first level")
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    sp.add_argument("--init", help="fine-tune from this checkpoint instead of starting fresh")
    sp.add_argument("--device", default="cpu", help="cpu or cuda")
    sp.add_argument("--workers", type=int, default=0,
                    help="processes simulating screens in parallel (use most CPU cores on a GPU)")
    sp.add_argument("--pool", type=int, default=600, help="simulated screens kept in memory")
    sp.add_argument("--read-weight", type=float, default=0.05,
                    help="weight of the character-reader loss (0 = off)")
    sp.add_argument("--reader", help="character reader checkpoint (default: train one and save "
                                     "it beside --out)")
    sp.add_argument("--reader-steps", type=int, default=1500)
    sp.add_argument("--small-text", type=float, default=32.0,
                    help="text below this size in px weighs up to 4x in the loss (0 = off)")
    sp.add_argument("--screens", metavar="DIR",
                    help="folder of real screenshots named <app>__<anything>.png to train on")
    sp.add_argument("--screens-share", type=float, default=0.6,
                    help="share of training screens taken from --screens")
    sp.add_argument("--screens-holdout", type=float, default=0.2,
                    help="share of the apps in --screens never trained on, for testing")
    sp.add_argument("--recordings", metavar="DIR",
                    help="folder of real recordings of known screens (.npz) to train on")
    sp.add_argument("--recordings-share", type=float, default=0.5,
                    help="share of all training frames taken from --recordings")
    sp.add_argument("--simple", type=float, default=0.35,
                    help="share of the drawn screens that are plain patterns or big text")
    sp.add_argument("--average", type=float, default=0.999,
                    help="decay of the running mean of the weights that is saved (0 = last step)")
    sp.set_defaults(fn=cmd_train_fold)

    sp = sub.add_parser("hash", help="SHA-256 a file (chain of custody)")
    sp.add_argument("file")
    sp.set_defaults(fn=cmd_hash)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv or ["live"])
    if args.fn is cmd_live:
        from rephos.live.terminal import unhurried

        with unhurried():
            return _run(args)
    return _run(args)


def _run(args) -> int:
    try:
        return args.fn(args)
    except (FileNotFoundError, NotImplementedError, ValueError, ConnectionError) as e:
        print(f"error: {e}", file=sys.stderr)
        if getattr(args, "from_icon", False):
            _message(str(e))
        return 2


def _message(text: str) -> None:
    """For whoever started from the icon and sees no terminal."""
    from tkinter import Tk, messagebox

    root = Tk()
    root.withdraw()
    messagebox.showerror("Re-Phosphor", text)
    root.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
