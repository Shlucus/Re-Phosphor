"""Colour-map evaluation on simulated captures: amplitude LUT baseline vs multi-harmonic map.

One experiment = a test card and a UI screen, both captured at every harmonic through the same
simulated cable (per-lane gains, skew, clock pair), rastered with the real rasterizer, stacked
coherently, then scored on tiles that are uniform in the ground truth:

- neutral-vs-colour F1 and neutral false-positive rate, against two truths (see `score`)
- median / mean CIEDE2000 between the estimated and true tile colour
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from rephos.colorize.colourmap import AmplitudeLUT, VibranceMap, _nearest, tile_means
from rephos.colorize.forward import Calibration, calibration_card, ui_screen
from rephos.colorize.palette import chroma, delta_e
from rephos.colorize.stack import as_complex, blanking_reference, coherent_stack
from rephos.config import Config, TargetConfig
from rephos.restore.degrade import (
    EmanationParams,
    LaneModel,
    Timing,
    emanation,
    simulate_harmonics,
    tmds_frame,
)


def uniform_tiles(rgb: np.ndarray, tile: int, margin: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """GT (H,W,3) -> (mask (Ht,Wt): tile + margin is one colour, tile mean colour (Ht,Wt,3))."""
    h, w = rgb.shape[0] // tile, rgb.shape[1] // tile
    pad = np.pad(rgb.astype(np.int16), ((margin, margin), (margin, margin), (0, 0)), mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view

    win = tile + 2 * margin
    v = sliding_window_view(pad, (win, win), axis=(0, 1))[::tile, ::tile][:h, :w]
    span = (v.max(axis=(-1, -2)) - v.min(axis=(-1, -2))).max(-1)
    return span <= 2, tile_means(rgb.astype(np.float64), tile)


def _f1(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp, fp = int(np.sum(pred & truth)), int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"f1": 2 * p * r / (p + r) if p + r else 0.0, "precision": p, "recall": r,
            "neutral_fpr": fp / max(1, int((~truth).sum()))}


def score(is_colour: np.ndarray, rgb_pred: np.ndarray | None, gt_rgb: np.ndarray,
          mask: np.ndarray, chroma_thr: float = 10.0) -> dict:
    """Two notions of "colour" are scored, because they differ on tinted greys:
    `lane` = R, G, B bytes not all equal (what TMDS physics can see: e.g. #E1E1E4 drives the
    blue pair with a different code), `perceptual` = CIELAB chroma > chroma_thr."""
    gt = gt_rgb[mask]
    g8 = gt.round()
    lane = (g8.max(1) - g8.min(1)) > 0
    perc = chroma(gt) > chroma_thr
    pred = np.asarray(is_colour)[mask]
    out = {"tiles": int(mask.sum()), "lane_colour_tiles": int(lane.sum()),
           "perceptual_colour_tiles": int(perc.sum())}
    out |= {f"lane_{k}": v for k, v in _f1(pred, lane).items()}
    out |= {f"perceptual_{k}": v for k, v in _f1(pred, perc).items()}
    if rgb_pred is not None:
        de = delta_e(np.asarray(rgb_pred)[mask], gt)
        out |= {"de_median": float(np.median(de)), "de_mean": float(de.mean()),
                "de_median_colour": float(np.median(de[perc])) if perc.any() else 0.0}
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


@dataclass
class ColourSimSpec:
    resolution: tuple[int, int] = (640, 480)
    h_total: int = 800
    v_total: int = 525
    refresh_hz: float = 60.0
    harmonics: tuple[int, ...] = (3, 4)
    sample_rate_sps: float = 20e6
    n_frames: int = 60
    block: int = 30
    snr_db: float = 0.0
    adc_bits: int | None = 8
    phase_noise: float = 2.0  # rad / sqrt(s)
    tile: int = 16
    lanes: str = "random"  # random | equal
    # Register each stack to the true screen before scoring, so colour-map quality is measured
    # apart from raster lock errors (which are reported as lock_error_px either way).
    oracle_sync: bool = True
    seed: int = 0

    @property
    def target(self) -> TargetConfig:
        return TargetConfig(resolution=self.resolution, refresh_hz=self.refresh_hz,
                            h_total=self.h_total, v_total=self.v_total)


def raster_frames(iq: np.ndarray, target: TargetConfig, fs: float, max_frames: int):
    from rephos.raster.gr_tempest import GrTempestRaster

    cfg = Config.model_validate({"target": target.model_dump(),
                                 "raster": {"method": "gr_tempest", "output": "complex",
                                            "max_frames": max_frames, "full_frame": True,
                                            "sync_refine_frames": 64}})
    for _, fr in GrTempestRaster(cfg, fs).run(iq):
        yield fr


def lock_error(st: np.ndarray, truth: np.ndarray) -> tuple[int, int]:
    """(dy, dx) that best aligns |truth| (full raster) onto |st| (circular)."""
    a, b = np.abs(st), np.abs(truth)
    f = np.fft.ifft2(np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean())))
    dy, dx = np.unravel_index(int(np.abs(f).argmax()), f.shape)
    vt, ht = st.shape
    return int((dy + vt // 2) % vt - vt // 2), int((dx + ht // 2) % ht - ht // 2)


def capture_stacks(img: np.ndarray, spec: ColourSimSpec, lanes: LaneModel, seed: int
                   ) -> tuple[list[np.ndarray], np.ndarray, list[dict]]:
    """Screen -> (stack per harmonic, magnitude mean at the first harmonic, infos), active area
    only, each divided by its capture's blanking reference."""
    p = EmanationParams(sample_rate_sps=spec.sample_rate_sps, snr_db=spec.snr_db,
                        freq_offset_hz=2500.0, adc_bits=spec.adc_bits,
                        phase_noise_rad_per_sqrt_s=spec.phase_noise, seed=seed)
    words = tmds_frame(img, spec.target, Timing())
    truth = emanation(words, spec.harmonics, lanes).reshape(len(spec.harmonics), spec.v_total,
                                                           spec.h_total)
    iqs = simulate_harmonics(img, spec.target, spec.n_frames + 2, p, spec.harmonics, lanes,
                             Timing())
    stacks, infos, mag = [], [], None
    w, h = spec.resolution
    for i, iq in enumerate(iqs):
        frames = list(raster_frames(iq, spec.target, spec.sample_rate_sps, spec.n_frames))
        st, info = coherent_stack(frames, spec.block, rows_per_frame=spec.v_total)
        err = lock_error(st, truth[i])
        info["lock_error_px"] = err
        if spec.oracle_sync and err != (0, 0):
            st = np.roll(st, (-err[0], -err[1]), axis=(0, 1))
            frames = [np.roll(as_complex(f), (-err[0], -err[1]), axis=(0, 1)) for f in frames]
        ref = blanking_reference(st, w, h)
        stacks.append(st[:h, :w] / ref)
        infos.append(info | {"blanking_ref": ref})
        if i == 0:  # magnitude path (CM0): mean |frame|, scaled by the blanking magnitude
            mag = np.mean([np.abs(as_complex(f)) for f in frames], 0)
            mag = mag[:h, :w] / float(np.mean(np.abs(st[h + 2 : -2])) or 1.0)
    return stacks, mag, infos


def run_colour_sim(spec: ColourSimSpec, log=print) -> dict:
    t0 = time.monotonic()
    rng = np.random.default_rng(spec.seed)
    w, h = spec.resolution
    lanes = (LaneModel.random(rng, spec.harmonics) if spec.lanes == "random"
             else LaneModel.equal(clock=True))
    card, boxes, card_rgb = calibration_card(w, h, seed=spec.seed)
    screen = ui_screen(w, h, seed=spec.seed)

    c_st, c_mag, c_info = capture_stacks(card, spec, lanes, spec.seed + 1)
    s_st, s_mag, s_info = capture_stacks(screen, spec, lanes, spec.seed + 2)
    log(f"captures + raster + stack: {time.monotonic() - t0:.1f}s")

    # Calibration from patch interiors (tile-sized windows at patch centres).
    m = spec.tile // 2
    ys = np.array([[st[(y0 + y1) // 2 - m:(y0 + y1) // 2 + m,
                       (x0 + x1) // 2 - m:(x0 + x1) // 2 + m].mean() for st in c_st]
                   for y0, y1, x0, x1 in boxes])
    amps = np.array([c_mag[(y0 + y1) // 2 - m:(y0 + y1) // 2 + m,
                           (x0 + x1) // 2 - m:(x0 + x1) // 2 + m].mean()
                     for y0, y1, x0, x1 in boxes])
    cal = Calibration.fit(ys, card_rgb, spec.harmonics)

    mask, gt = uniform_tiles(screen, spec.tile)
    shape = mask.shape

    lut = AmplitudeLUT.fit(amps, card_rgb)
    cls_, lut_colour = lut.predict(tile_means(s_mag, spec.tile).ravel())
    res = {"_screen": screen, "_mag": s_mag, "_lut_rgb": lut.rgb(cls_).reshape(*shape, 3),
           "spec": asdict(spec), "calibration_residual": round(cal.residual, 4),
           "phase_drift_rad": round(max(i["phase_drift_rad"] for i in s_info), 3),
           "lock_error_px": [list(i["lock_error_px"]) for i in c_info + s_info],
           "cm0_lut": score(lut_colour.reshape(shape), lut.rgb(cls_).reshape(*shape, 3), gt, mask)}

    y = np.stack([tile_means(st, spec.tile) for st in s_st], -1).reshape(-1, len(spec.harmonics))
    for name, ks in (("cm2_one_harmonic", spec.harmonics[:1]), ("cm2_map", spec.harmonics)):
        sel = [spec.harmonics.index(k) for k in ks]
        cal_k = Calibration(tuple(ks), cal.weights[sel])
        vm = VibranceMap(cal_k)
        out = vm(y[:, sel])
        # Threshold from the test card: off-locus distance of its neutral patches.
        cy = ys[:, sel] / vm.norm
        neutral = chroma(card_rgb) <= 10
        thr = 2.0 * float(np.quantile(_nearest(cy[neutral], vm.locus / vm.norm)[1], 0.9))
        is_col = out["vibrance"] > thr
        res[name] = score(is_col.reshape(shape), out["rgb"].reshape(*shape, 3), gt, mask)
        res[name]["threshold"] = round(thr, 4)
        res["_" + name] = out | {"mask": mask, "gt": gt, "thr": thr}
    res["seconds"] = round(time.monotonic() - t0, 1)
    return res


def montage(res: dict, path) -> None:
    """Side-by-side picture of one colour-sim result: true screen, what the radio gives
    (greyscale), the brightness-band guess, the 2-harmonic vibrance map, its colour guess and
    the greyscale capture tinted where the map says colour is."""
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    screen = res["_screen"]
    h, w = screen.shape[:2]
    up = lambda a: cv2.resize(np.asarray(a, np.float32), (w, h),  # noqa: E731
                              interpolation=cv2.INTER_NEAREST)
    mag = res["_mag"]
    lo, hi = np.percentile(mag, [1, 99])
    grey = np.clip((mag - lo) / (hi - lo + 1e-12), 0, 1)
    grey3 = np.repeat(grey[..., None], 3, -1)
    m = res["_cm2_map"]
    vib = m["vibrance"].reshape(m["mask"].shape)
    v = np.clip(vib / (4 * m["thr"]), 0, 1)
    heat = cv2.applyColorMap((up(v) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    guess = up(m["rgb"].reshape(*m["mask"].shape, 3) / 255.0)
    on = up((vib > m["thr"]).astype(np.float32))[..., None]
    soft = cv2.GaussianBlur(on, (0, 0), 6)[..., None] if on.ndim == 3 else on
    tinted = grey3 * (1 - soft) + (0.35 * grey3 + 0.65 * guess) * soft
    panels = [("true screen", screen / 255.0),
              ("radio, greyscale stack (what restore sees)", grey3),
              ("brightness lookup, 1 harmonic (CM0)", up(res["_lut_rgb"] / 255.0)),
              ("colour map, 2 harmonics (vibrance)", heat / 255.0),
              ("2-harmonic colour guess per tile", guess),
              ("greyscale + map tint", tinted)]
    font = ImageFont.load_default(size=max(14, h // 26))
    bar = font.size + 10
    tiles = []
    for name, a in panels:
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, w, bar], fill=(0, 0, 0))
        d.text((6, 4), name, fill=(255, 210, 0), font=font)
        tiles.append(im)
    gap = 8
    out = Image.new("RGB", (3 * w + 2 * gap, 2 * h + gap), (40, 40, 40))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % 3) * (w + gap), (i // 3) * (h + gap)))
    out.save(path)
