"""Stage 1 - RASTER: IQ -> synchronized frames + sync_meta.json.

Offline-from-IQ rastering (reproducible, iterate
without the radio). Four methods:

* builtin       - naive numpy rasterizer driven purely by the pinned timing in config. No sync
                  tracking, so it only works when timing is exact (synthetic sample, short
                  captures). It exists so Phase A runs with zero external deps. It is NOT a
                  replacement for gr-tempest's frame sync.
* live          - the lock and averaging of the live view (raster/live_fold.py): one clear picture
                  per recording. The one to use for real recordings.
* gr_tempest    - offline port of deep-tempest's gr-tempest chain (raster/gr_tempest.py): measured
                  frame period, carrier-drift de-rotation, band-limited resampling, blanking lock.
                  With `raster.gr_tempest_cmd` set it shells out to an external dump instead.
* import_frames - pass-through import of frames already rastered by TempestSDR / gr-tempest,
                  including deep-tempest's RG-encoded PNGs (R = I, G = Q).

Frames are written as .npy: complex -> (2,H,W) float32 [I,Q]; magnitude -> (H,W) float32,
plus a 16-bit .png preview of the magnitude.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from rephos.capture.resolution import center_freq
from rephos.config import Config
from rephos.io_utils import (
    frame_name,
    iter_iq,
    magnitude,
    read_frame,
    read_iq,
    sha256_file,
    write_json,
    write_png16,
)
from rephos.pipeline import StageContext, StageResult
from rephos.raster.gr_tempest import GrTempestRaster
from rephos.raster.live_fold import LiveRaster


def raster_geometry(cfg: Config, sample_rate: float) -> dict:
    t, r = cfg.target, cfg.raster
    w, h = t.resolution
    s_per_px = sample_rate / t.pixel_clock
    return {
        "width_out": r.width or w,
        "height": h,
        "samples_per_px": s_per_px,
        "samples_per_line": t.h_total * s_per_px,
        "samples_per_frame": t.h_total * t.v_total * s_per_px,
    }


def raster_builtin(iq: np.ndarray, cfg: Config, sample_rate: float, complex_out: bool):
    """Yield (src_index, frame) by interpolating IQ at each active pixel's sample position."""
    t, r = cfg.target, cfg.raster
    g = raster_geometry(cfg, sample_rate)
    w_act, _ = t.resolution
    W, H, spp = g["width_out"], g["height"], g["samples_per_px"]
    # Pixel-space x positions (centres) of output columns within a line, then -> sample index.
    # Sample n integrates pixels [n/spp, (n+1)/spp), so its centre sits at pixel (n+0.5)/spp.
    xs = r.h_offset_px + (np.arange(W) + 0.5) * (w_act / W)
    lines = r.v_offset_lines + np.arange(H)
    n_frames = int((len(iq) - 1) // g["samples_per_frame"])
    if r.max_frames is not None:
        n_frames = min(n_frames, r.max_frames)
    for f in range(n_frames):
        px = (f * t.v_total + lines)[:, None] * t.h_total + xs[None, :]
        pos = px * spp - 0.5
        lo = int(np.floor(pos.min()))
        hi = min(int(np.ceil(pos.max())) + 2, len(iq))
        seg = np.asarray(iq[max(lo, 0) : hi])
        grid = np.arange(max(lo, 0), max(lo, 0) + seg.size, dtype=np.float64)
        re = np.interp(pos.ravel(), grid, seg.real).reshape(H, W)
        im = np.interp(pos.ravel(), grid, seg.imag).reshape(H, W)
        frame = np.stack([re, im]).astype(np.float32)
        yield f, (frame if complex_out else magnitude(frame))


class RasterStage:
    name = "raster"
    version = "0.1.0"

    def params(self, cfg: Config) -> dict:
        return {"raster": cfg.raster.model_dump(mode="json"),
                "target": cfg.target.model_dump(mode="json")}

    def input_hashes(self, ctx: StageContext) -> list[str]:
        r = ctx.cfg.raster
        if r.method == "import_frames":
            return [sha256_file(p) for p in _import_list(r.frames_dir)]
        return [o["sha256"] for o in (ctx.prev_meta or {}).get("outputs", [])]

    def run(self, ctx: StageContext) -> StageResult:
        cfg, r = ctx.cfg, ctx.cfg.raster
        complex_out = r.output == "complex"
        fs = (ctx.prev_meta or {}).get("sample_rate_sps", cfg.capture.sample_rate_sps)
        native = live = None
        if r.method == "builtin":
            frames = raster_builtin(read_iq(_iq_input(ctx)), cfg, fs, complex_out)
        elif r.method == "import_frames":
            frames = ((i, _read_import(p, r.import_format))
                      for i, p in enumerate(_import_list(r.frames_dir)))
            if complex_out:
                frames = (_require_complex(i, f) for i, f in frames)
        elif r.method == "live":
            c = cfg.capture
            live = LiveRaster(cfg, fs, (ctx.prev_meta or {}).get("center_freq_hz") or center_freq(cfg))
            frames = live.run(iter_iq(_iq_input(ctx), c.chunk_samples))
        elif r.gr_tempest_cmd:
            frames = _gr_tempest(ctx, fs)
        else:
            native = GrTempestRaster(cfg, fs)
            frames = native.run(read_iq(_iq_input(ctx)))

        outputs: list[Path] = []
        for idx, (src, fr) in enumerate(frames):
            npy = ctx.out_dir / frame_name(idx, src, "npy")
            np.save(npy, fr)
            write_png16(npy.with_suffix(".png"), magnitude(fr))
            outputs.append(npy)
        if not outputs:
            raise RuntimeError("raster produced no frames (capture too short for one frame?)")

        g = raster_geometry(cfg, fs)
        sync = {  # written by OUR adapter from the configured params (stock gr-tempest emits none)
            "method": r.method,
            "representation": "complex_iq_2ch" if complex_out else "magnitude",
            "resolution": list(cfg.target.resolution),
            "refresh_hz": cfg.target.refresh_hz,
            "pixel_clock_hz": cfg.target.pixel_clock,
            "h_total": cfg.target.h_total,
            "v_total": cfg.target.v_total,
            "h_offset_px": r.h_offset_px,
            "v_offset_lines": r.v_offset_lines,
            "sample_rate_sps": fs,
            **g,
            "n_frames": len(outputs),
        }
        if native is not None:  # measured, not just configured
            sync["measured"] = native.sync.as_dict()
        if live is not None:
            sync["measured"] = live.measured
        write_json(ctx.out_dir / "sync_meta.json", sync)
        return StageResult(outputs=outputs, notes=f"{len(outputs)} frames via {r.method}",
                           extra={"sync": sync})


def _import_list(frames_dir: Path | None) -> list[Path]:
    if frames_dir is None or not Path(frames_dir).is_dir():
        raise FileNotFoundError(f"raster.frames_dir not found: {frames_dir}")
    files = sorted(Path(frames_dir).glob("*.npy")) or sorted(Path(frames_dir).glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no .npy/.png frames in {frames_dir}")
    return files


def _iq_input(ctx: StageContext) -> Path:
    iq = ctx.prev_outputs(".cf32") or ctx.prev_outputs(".cu8")
    if not iq:
        raise FileNotFoundError(f"raster({ctx.cfg.raster.method}) needs a capture stage IQ input")
    return iq[0]


def _read_import(path: Path, fmt: str) -> np.ndarray:
    """Read one imported frame. deep-tempest PNGs carry I in R and Q in G (B unused), jointly
    min-max scaled to 0..255, so zero is unknown: centre on the joint mean (baseband I/Q averages
    to ~0 once the carrier is de-rotated). Scale is arbitrary; downstream stages re-normalise."""
    f = read_frame(path)
    rgb = f.ndim == 3 and f.shape[-1] in (3, 4)
    # auto: deep-tempest layout = empty blue channel with distinct R/G; anything else is gray.
    rg = rgb and not np.any(f[..., 2]) and not np.array_equal(f[..., 0], f[..., 1])
    if fmt == "gray" or (fmt == "auto" and not rg):
        return f.mean(axis=-1).astype(np.float32) if rgb else f
    if not rgb:
        raise ValueError(f"{path}: import_format=deep_tempest_rg needs an RGB PNG")
    iq = np.moveaxis(f[..., :2], -1, 0) / 255.0
    return (iq - iq.mean()).astype(np.float32)


def _require_complex(i: int, f: np.ndarray):
    if not (f.ndim == 3 and f.shape[0] == 2):
        raise ValueError("raster.output=complex but imported frames are not (2,H,W) I/Q; "
                         "set raster.output=magnitude for TempestSDR/stock gr-tempest frames")
    return i, f


def _gr_tempest(ctx: StageContext, fs: float):
    r = ctx.cfg.raster
    if not r.gr_tempest_cmd:
        raise NotImplementedError(
            "raster.method=gr_tempest is not wired in Phase A: install deep-tempest's gr-tempest "
            "fork and set raster.gr_tempest_cmd (argv with {iq} and {out} placeholders), or use "
            "method=builtin / import_frames."
        )
    iq = ctx.prev_outputs(".cf32")[0]
    dump = ctx.out_dir / "_gr_tempest_dump"
    dump.mkdir()
    argv = [a.format(iq=iq, out=dump, fs=fs) for a in r.gr_tempest_cmd]
    subprocess.run(argv, check=True)
    for i, p in enumerate(_import_list(dump)):
        yield i, read_frame(p)
