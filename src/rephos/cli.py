"""`rephos` CLI.

    rephos run      --config configs/file_replay.yaml [--force] [--set stack.n_frames=20]
    rephos stage    stack --config configs/file_replay.yaml
    rephos info     --config configs/hackrf_1080p.yaml      # resolution math before capture
    rephos validate --config configs/default.yaml
    rephos make-sample [--out data/samples/tiny.cf32]
    rephos hash     <file>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from rephos import __version__
from rephos.config import STAGES, load_config
from rephos.pipeline import LEGAL_NOTICE, Pipeline


def _overrides(pairs: list[str]) -> dict:
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        if not _:
            raise SystemExit(f"--set expects key=value, got {p!r}")
        out[k] = yaml.safe_load(v)
    return out


def _cfg(args):
    return load_config(args.config, _overrides(args.set))


def cmd_run(args) -> int:
    m = Pipeline(_cfg(args)).run(force=args.force)
    print(json.dumps({s["stage"]: s["status"] for s in m["stages"]}))
    return 0


def cmd_stage(args) -> int:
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


def cmd_hash(args) -> int:
    from rephos.io_utils import sha256_file

    print(f"{sha256_file(args.file)}  {args.file}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rephos", description="Re-Phosphor TEMPEST reconstruction")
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

    sp = sub.add_parser("hash", help="SHA-256 a file (chain of custody)")
    sp.add_argument("file")
    sp.set_defaults(fn=cmd_hash)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (FileNotFoundError, NotImplementedError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
