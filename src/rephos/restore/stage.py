"""Stage 3 - RESTORE: stacked / complex frame -> restored grayscale frame (inference only).

Minimal G1 path: feed the stack stage's output through a pretrained DRUNet (Deep-TEMPEST's
released checkpoint, or any UNetRes fine-tune). No training happens here.

Outputs: restored.npy (float32 HxW in [0, 1]), restored.png (8-bit, what OCR should read),
restore_input.png (magnitude of exactly what the network saw, for eyeballing).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from rephos.config import Config
from rephos.io_utils import magnitude, read_frame, sha256_file, write_png16
from rephos.pipeline import StageContext, StageResult
from rephos.restore.preprocess import prepare

WEIGHTS_HINT = (
    "Download Deep-TEMPEST's pretrained DRUNet (linked from "
    "https://github.com/emidan19/deep-tempest/tree/main/end-to-end, 'pre-trained model'), "
    "save it under checkpoints/ and set restore.checkpoint to its path."
)


def _torch():
    try:
        import torch
    except ImportError:
        raise ImportError(
            "restore needs PyTorch: pip install -e '.[restore]' (install torch from the CUDA index "
            "that matches your GPU first, see README)."
        ) from None
    return torch


def _checkpoint(cfg: Config) -> Path:
    ck = cfg.restore.checkpoint
    if ck is None or not Path(ck).is_file():
        raise FileNotFoundError(f"restore.checkpoint not found: {ck}. {WEIGHTS_HINT}")
    return Path(ck)


def _device(torch, want: str) -> str:
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("restore.device=cuda but torch sees no CUDA device")
    return want


def run_model(model, x: np.ndarray, device: str, fp16: bool, tile: int | None,
              overlap: int) -> np.ndarray:
    """(C,H,W) float32 -> (H,W) float32, optionally tiled with overlap (inner regions kept)."""
    torch = _torch()
    dtype = torch.float16 if fp16 else torch.float32
    model = model.to(device=device, dtype=dtype)

    def infer(a: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(np.ascontiguousarray(a))[None].to(device=device, dtype=dtype)
        with torch.inference_mode():
            return model(t)[0, 0].float().cpu().numpy()

    _, H, W = x.shape
    if tile is None or (H <= tile and W <= tile):
        return infer(x)
    step = max(8, tile - 2 * overlap)
    out = np.zeros((H, W), np.float32)
    for y0 in range(0, H, step):
        for x0 in range(0, W, step):
            y1, x1 = min(y0 + step, H), min(x0 + step, W)
            ya, xa = max(0, y0 - overlap), max(0, x0 - overlap)
            yb, xb = min(H, y1 + overlap), min(W, x1 + overlap)
            r = infer(x[:, ya:yb, xa:xb])
            out[y0:y1, x0:x1] = r[y0 - ya : y1 - ya, x0 - xa : x1 - xa]
    return out


def select_input(ctx: StageContext, in_nc: int) -> tuple[str, np.ndarray]:
    """Pick the network input per restore.input; returns (name, (C,H,W) float array)."""
    want = ctx.cfg.restore.input
    stacked = ctx.prev_outputs("stacked.npy")
    cref = ctx.prev_outputs("complex_ref.npy")
    if want == "auto":
        want = "complex_ref" if in_nc == 2 else "stacked"
    if want in ("complex_ref", "stacked_phase_ref") and not cref:
        raise FileNotFoundError(
            f"restore.input={want} needs complex_ref.npy from the stack stage: set "
            "raster.output=complex (a 2-channel model was trained on complex I/Q)."
        )
    if want == "stacked" and not stacked:
        raise FileNotFoundError("restore.input=stacked needs stacked.npy from the stack stage")
    if want == "complex_ref":
        arr = read_frame(cref[0])
    elif want == "stacked_phase_ref":
        ref = read_frame(cref[0])
        mag = read_frame(stacked[0])
        ph = np.arctan2(ref[1], ref[0])
        arr = np.stack([mag * np.cos(ph), mag * np.sin(ph)])
    else:
        arr = read_frame(stacked[0])[None]
    if arr.shape[0] != in_nc:
        raise ValueError(f"restore.input={want} gives {arr.shape[0]} channel(s) but the "
                         f"checkpoint expects {in_nc}")
    return want, arr.astype(np.float32)


class RestoreStage:
    name = "restore"
    version = "0.1.0"

    def params(self, cfg: Config) -> dict:
        return {"restore": cfg.restore.model_dump(mode="json")}

    def input_hashes(self, ctx: StageContext) -> list[str]:
        prev = [o["sha256"] for o in (ctx.prev_meta or {}).get("outputs", [])]
        return prev + [sha256_file(_checkpoint(ctx.cfg))]  # new weights => re-run

    def run(self, ctx: StageContext) -> StageResult:
        cfg, rc = ctx.cfg, ctx.cfg.restore
        if rc.model != "drunet":
            raise NotImplementedError("restore.model=nafnet is not built yet (add only if DRUNet "
                                      "plateaus on CER)")
        torch = _torch()
        from rephos.restore.drunet import load_drunet

        torch.manual_seed(cfg.run.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        device = _device(torch, rc.device)
        model, layout = load_drunet(_checkpoint(cfg), device)
        if rc.channels is not None and rc.channels != layout["in_nc"]:
            raise ValueError(f"restore.channels={rc.channels} but the checkpoint takes "
                             f"{layout['in_nc']} input channel(s); set channels: null")
        src, raw = select_input(ctx, layout["in_nc"])
        x = prepare(raw, rc.preprocess)
        out = run_model(model, x, device, rc.precision == "fp16" and device == "cuda",
                        rc.tile, rc.tile_overlap)
        out = np.clip(out, 0.0, 1.0).astype(np.float32)

        npy = ctx.out_dir / "restored.npy"
        np.save(npy, out)
        png = ctx.out_dir / "restored.png"
        Image.fromarray(np.round(out * 255.0).astype(np.uint8)).save(png)
        write_png16(ctx.out_dir / "restore_input.png", magnitude(x) if x.shape[0] == 2 else x[0])
        return StageResult(
            outputs=[npy, png],
            notes=f"drunet on {src} ({rc.preprocess} preprocessing, {device})",
            extra={"input": src, "device": device, "layout": {**layout, "nc": list(layout["nc"])},
                   "checkpoint": str(rc.checkpoint)},
        )
