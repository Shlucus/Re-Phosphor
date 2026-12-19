"""`rephos live` main loop: acquire -> lock line rate -> rolling fold -> view every refresh."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import numpy as np

from rephos.live.folder import (
    CropLock,
    LiveFolder,
    active_view,
    cu8_envelope,
    find_blanking,
    refine_line_rate,
    search_line_rate,
    to_gray8,
)


@dataclass
class LiveConfig:
    rate_sps: float = 2.5e6
    pixel_clock_hz: float = 40.0e6
    width: int = 800
    height: int = 600
    h_total: int = 1056
    v_total: int = 628
    memory_s: float = 0.5
    refresh_s: float = 0.25
    chunk_s: float = 0.25          # never longer than refresh_s (see run_live)
    crop_every_s: float = 1.0
    acquire_s: float = 3.0
    pll_bw_hz: float = 0.3
    crop: bool = True
    min_snr_db: float = 15.0
    adaptive: bool = True          # slow average where still, fast where moving
    smooth_rows: int | None = None  # None: from how many pixels one sample spans
    max_load: float = 0.75          # stretch the view interval if the host is busier than this

    @property
    def nominal_line_rate(self) -> float:
        return self.pixel_clock_hz / self.h_total

    @property
    def px_per_sample(self) -> float:
        return self.pixel_clock_hz / self.rate_sps

    @property
    def rows_to_smooth(self) -> int:
        """A sample spans many pixels across but one line down: blur about a fifth as many
        lines as it spans pixels (16 px -> 3 lines at 800x600, 59 px -> 12 at 1080p)."""
        if self.smooth_rows is not None:
            return max(1, self.smooth_rows)
        return int(min(15, max(1, round(self.px_per_sample / 5))))


def run_live(cfg: LiveConfig, source, sinks: list, max_seconds: float | None = None,
             log=None) -> LiveFolder | None:
    log = log or (lambda m: print(m, flush=True))
    # a view can't come faster than a chunk (refresh_s 0 = a view per chunk)
    chunk_s = min(cfg.chunk_s, cfg.refresh_s) if cfg.refresh_s > 0 else cfg.chunk_s
    chunk_bytes = 2 * int(round(cfg.rate_sps * chunk_s))
    chunks = source.chunks(chunk_bytes)

    # 1) acquire + estimate the line rate
    acq = []
    need = int(cfg.acquire_s / chunk_s)
    for b in chunks:
        if getattr(source, "last_gap_bytes", 0):
            acq = []                  # the estimate needs unbroken samples: start over
        acq.append(cu8_envelope(b))
        if len(acq) >= need:
            break
    if not acq:
        log("no samples from source")
        return None
    env0 = np.concatenate(acq)
    fl, snr = search_line_rate(env0, cfg.rate_sps, cfg.nominal_line_rate)
    if snr >= cfg.min_snr_db:
        fl = refine_line_rate(env0, cfg.rate_sps, fl)
    ppm = (fl / cfg.nominal_line_rate - 1) * 1e6
    log(f"line rate {fl:.3f} Hz ({ppm:+.1f} ppm vs {cfg.nominal_line_rate:.3f}), "
        f"strongest harmonic {snr:.1f} dB")
    if snr < cfg.min_snr_db:
        log(f"WARNING: weak line-rate signal (<{cfg.min_snr_db:.0f} dB): no lock likely. "
            "Check frequency, antenna on the cable, screen mode.")

    folder = LiveFolder(cfg.rate_sps, fl, cfg.v_total, cols=view_cols(cfg), memory_s=cfg.memory_s,
                        pll_bw_hz=cfg.pll_bw_hz)
    folder.state.snr_db = snr
    for e in acq:
        folder.push(e)

    # 2) live loop
    crop = CropLock()
    t_start = time.monotonic()
    t_next = t_start
    t_crop = t_start
    busy = 0.0
    frames = 0
    refresh = cfg.refresh_s
    load = 0.0                         # recent share of wall time spent working
    paced = getattr(source, "realtime", False)   # a live radio, or a file replayed in real time
    rows = cfg.rows_to_smooth
    h_blank = 1 - cfg.width / cfg.h_total
    col_tol = max(1, round(0.02 * folder.cols))
    for b in chunks:
        t0 = time.monotonic()
        gap = getattr(source, "last_gap_bytes", 0)
        if gap:
            folder.skip(gap // 2)
        folder.push(cu8_envelope(b))
        for s in sinks:
            if hasattr(s, "poll") and not s.poll():
                max_seconds = 0.0  # window closed
        now = time.monotonic()
        if now >= t_next - 0.5 * chunk_s:   # chunks arrive on a fixed beat: don't miss one
            img = folder.view(cfg.adaptive, rows)
            if cfg.crop:
                # the raster only moves on a slip, so the (costly) search runs about once a
                # second; CropLock still wants a few agreeing looks before it moves the crop
                if crop.origin is None or now >= t_crop:
                    found = find_blanking(folder.slow_image(), h_blank, cfg.v_total - cfg.height)
                    crop.update(found, tol=max(2, cfg.v_total // 300), col_tol=col_tol)
                    t_crop = now + cfg.crop_every_s
                img = active_view(img, cfg.width, cfg.height, cfg.h_total, cfg.v_total,
                                  origin=crop.origin)
            g = to_gray8(img)
            alive = all(s.show(g) for s in sinks)
            frames += 1
            elapsed = max(now - t_start, 1e-9)
            sys.stderr.write(f"\r[{elapsed:6.1f}s] line {folder.state.line_rate:.3f} Hz  "
                             f"slips {folder.slips}  dropped {getattr(source, 'dropped_s', 0.0):.1f}s  "
                             f"cpu {100 * busy / elapsed:4.0f}%  "
                             f"views {frames} ({1 / max(refresh, chunk_s):.0f}/s)   ")
            sys.stderr.flush()
            t_next = max(t_next + refresh, now - 0.5 * chunk_s)
            if not alive:
                break
        work = time.monotonic() - t0
        busy += work
        if paced:
            # a slow host shows fewer views rather than dropping radio samples
            load += 0.2 * (work / chunk_s - load)
            if load > cfg.max_load:
                refresh = min(2.0, max(refresh, chunk_s) * 1.25)
            elif load < 0.5 * cfg.max_load and refresh > cfg.refresh_s:
                refresh = max(cfg.refresh_s, refresh / 1.25)
        if max_seconds is not None and now - t_start >= max_seconds:
            break
    sys.stderr.write("\n")
    return folder


def view_cols(cfg: LiveConfig) -> int:
    """Raster columns: about one bin per sample."""
    return max(8, round(cfg.rate_sps / cfg.nominal_line_rate))


def view_shape(cfg: LiveConfig) -> tuple[int, int]:
    """(height, width) of the frames run_live hands to the sinks."""
    cols = view_cols(cfg)
    if not cfg.crop:
        return cfg.v_total, cols
    return cfg.height, max(1, int(round(cols * cfg.width / cfg.h_total)))
