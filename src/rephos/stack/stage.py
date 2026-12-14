"""Stage 2 - STACK: latency-budgeted, scene-aware accumulation.

Modes
* pinned (`n_frames: <int>`): consume exactly that many frames. Deterministic + cacheable.
  Use for replay / CI / eval.
* budget (`n_frames: auto`): accumulate until `latency_budget_s - downstream_estimate_s` of wall
  clock, or until the sqrt(N) knee (early-stop). LIVE-ONLY; not reproducible, never cached.

Representation: stack MAGNITUDE for SNR, and carry a complex
single frame (`complex_ref.npy`, first frame of the primary segment) forward for restore.
Complex frames are never averaged (ECC-on-magnitude is not phase-coherent).

Outputs: stacked.npy (primary segment, float32 HxW) + stacked.png preview, complex_ref.npy when
the raster is 2-channel, seg_XX.npy per segment when a scene change split the capture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rephos.config import Config
from rephos.io_utils import magnitude, read_frame, write_png16
from rephos.pipeline import StageContext, StageResult
from rephos.stack.align import apply_shift, estimate_shift
from rephos.stack.combine import Welford, combine
from rephos.stack.scene import SceneChangeDetector


@dataclass
class Segment:
    welford: Welford  # sub-pixel aligned frames: what gets combined
    det: Welford  # integer-shifted frames: scene-change noise floor (bilinear resampling would
    #              smooth noise and bias the floor low, causing false resets)
    frames: list[tuple[Path, float, float]] = field(default_factory=list)  # (path, dx, dy)
    src_range: list[int] = field(default_factory=list)

    @property
    def n(self) -> int:
        return self.welford.n

    def add(self, path: Path, dx: float, dy: float, m: np.ndarray, idx: int) -> None:
        self.welford.update(apply_shift(m, dx, dy))
        self.det.update(int_shift(m, dx, dy))
        self.frames.append((path, dx, dy))
        self.src_range.append(idx)

    def reread(self):
        for p, dx, dy in self.frames:
            yield apply_shift(magnitude(read_frame(p)), dx, dy).astype(np.float64)


def int_shift(m: np.ndarray, dx: float, dy: float) -> np.ndarray:
    return apply_shift(m, float(round(dx)), float(round(dy)))


class StackStage:
    name = "stack"
    version = "0.1.0"

    def params(self, cfg: Config) -> dict:
        return cfg.stack.model_dump(mode="json")

    def input_hashes(self, ctx: StageContext) -> list[str]:
        return [o["sha256"] for o in (ctx.prev_meta or {}).get("outputs", [])]

    def run(self, ctx: StageContext) -> StageResult:
        s = ctx.cfg.stack
        files = ctx.prev_outputs(".npy")
        if not files:
            raise FileNotFoundError("stack needs raster frames (.npy) as input")
        pinned = s.n_frames != "auto"
        budget = s.latency_budget_s - s.downstream_estimate_s

        first = read_frame(files[0])
        is_complex = first.ndim == 3 and first.shape[0] == 2
        shape = magnitude(first).shape
        det = (SceneChangeDetector(shape, s.scene_change_grid, s.scene_change_threshold,
                                   s.scene_change_min_tiles, s.scene_change_confirm,
                                   s.scene_change_ignore, s.min_frames)
               if s.scene_change_reset else None)

        raw = Welford(shape)  # unaligned, whole capture: the "before" inter-frame std
        segments: list[Segment] = []
        pending: list[tuple[int, Path, np.ndarray]] = []
        fallbacks, consumed, stop = 0, 0, "exhausted"
        max_shift = 0.0
        t0 = ctx.clock()

        def start_segment(items: list[tuple[int, Path, np.ndarray]]) -> Segment:
            seg = Segment(Welford(shape), Welford(shape))
            for j, (i, p, m) in enumerate(items):
                dx = dy = 0.0
                if j:
                    dx, dy, _ = estimate_shift(seg.welford.mean, m, s.align, s.align_downscale,
                                               s.ecc_iterations)
                seg.add(p, dx, dy, m, i)
            segments.append(seg)
            return seg

        seg: Segment | None = None
        for i, p in enumerate(files):
            if pinned and consumed >= s.n_frames:
                stop = "n_frames"
                break
            if not pinned and ctx.clock() - t0 >= budget:
                stop = "latency_budget"
                break
            m = magnitude(read_frame(p)).astype(np.float64)
            consumed += 1
            raw.update(m)
            if seg is None:
                seg = start_segment([(i, p, m)])
                continue
            dx, dy, used = estimate_shift(seg.welford.mean, m, s.align, s.align_downscale,
                                          s.ecc_iterations)
            fallbacks += used.endswith("(fallback)")
            if det is not None and det.fires(int_shift(m, dx, dy), seg.det.mean, seg.det.var,
                                             seg.n):
                pending.append((i, p, m))
                if len(pending) >= s.scene_change_confirm:
                    seg = start_segment(pending)  # flush: the changed frames seed a new stack
                    pending = []
                continue
            for pi, pp, pm in pending:  # false alarm: keep those frames (sigma-clip copes)
                pdx, pdy, _ = estimate_shift(seg.welford.mean, pm, s.align, s.align_downscale,
                                             s.ecc_iterations)
                seg.add(pp, pdx, pdy, pm, pi)
            pending = []
            prev = seg.welford.mean.copy()
            seg.add(p, dx, dy, m, i)
            max_shift = max(max_shift, abs(dx), abs(dy))
            if not pinned and s.early_stop and seg.n >= s.min_frames:
                delta = np.linalg.norm(seg.welford.mean - prev) / max(
                    np.linalg.norm(seg.welford.mean), 1e-12)
                if delta < s.early_stop_threshold:
                    stop = "early_stop"
                    break
        if pending and seg is not None:  # input ended mid-confirmation: not a scene change
            for pi, pp, pm in pending:
                pdx, pdy, _ = estimate_shift(seg.welford.mean, pm, s.align, s.align_downscale,
                                             s.ecc_iterations)
                seg.add(pp, pdx, pdy, pm, pi)
        realized = ctx.clock() - t0
        if pinned and consumed < s.n_frames:
            stop = f"exhausted({consumed}<{s.n_frames})"

        if s.primary_segment == "last":
            primary = len(segments) - 1
        else:
            primary = max(range(len(segments)), key=lambda k: (segments[k].n, k))

        outputs: list[Path] = []
        seg_meta = []
        for k, sg in enumerate(segments):
            img, cmeta = combine(s.combine, sg.welford, sg.reread, s.sigma)
            img = img.astype(np.float32)
            noise_after = float(np.sqrt(sg.welford.var.mean() / sg.n)) if sg.n > 1 else None
            seg_meta.append({"index": k, "n_frames": sg.n,
                             "src_frames": [sg.src_range[0], sg.src_range[-1]],
                             "inter_frame_std_aligned": float(np.sqrt(sg.welford.var.mean())),
                             "stack_noise_std_est": noise_after, **cmeta})
            if len(segments) > 1:
                outputs.append(ctx.out_dir / f"seg_{k:02d}.npy")
                np.save(outputs[-1], img)
            if k == primary:
                main = ctx.out_dir / "stacked.npy"
                np.save(main, img)
                write_png16(main.with_suffix(".png"), img)
                outputs.insert(0, main)
                if is_complex:
                    ref = ctx.out_dir / "complex_ref.npy"
                    np.save(ref, read_frame(sg.frames[0][0]))
                    outputs.insert(1, ref)

        std_before = float(np.sqrt(raw.var.mean())) if raw.n > 1 else None
        pm = seg_meta[primary]
        extra = {
            "mode": "pinned" if pinned else "budget",
            "stop_reason": stop,
            "n_frames_consumed": consumed,
            "n_frames_used": pm["n_frames"],
            "realized_latency_s": round(realized, 4),
            "align_method": s.align,
            "align_fallbacks": int(fallbacks),
            "max_abs_shift_px": round(max_shift, 3),
            "inter_frame_std_before": std_before,
            "inter_frame_std_after": pm["stack_noise_std_est"],
            "scene_resets": len(segments) - 1,
            "primary_segment": primary,
            "segments": seg_meta,
            "representation": "magnitude_stack+complex_single" if is_complex else "magnitude",
        }
        return StageResult(outputs=outputs, deterministic=pinned, extra=extra,
                           notes=f"{pm['n_frames']} frames in primary segment, "
                                 f"{len(segments) - 1} scene reset(s), stop={stop}")
