"""Fine-tune DRUNet on simulated captures, with or without the colour-map input (gate G1c A/B).

Both arms start from the same weights, see the same samples in the same order and train for the
same steps; the only difference is the third input channel (zeros for the no-map arm). The
map channel is added to the pretrained 2-channel head with zero-initialised weights, so at step
0 both arms are exactly the pretrained model.

CPU smoke run (tiny network, minutes):   rephos train-hint --steps 30 --tiny
GPU run on the pretrained checkpoint:     rephos train-hint --checkpoint ckpt.pth --steps 20000
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rephos.restore.colour_hint import HintSimSpec, make_sample
from rephos.restore.drunet import UNetRes, load_drunet


@dataclass
class TrainSpec:
    use_map: bool = True
    steps: int = 2000
    batch: int = 8
    crop: int = 256
    crops_per_sample: int = 4
    lr: float = 1e-4
    seed: int = 0
    workers: int = 2
    checkpoint: str | None = None  # pretrained 2-channel DRUNet; None = random init
    tiny: bool = False  # small network for CPU smoke tests
    device: str = "auto"
    amp: bool = True  # bf16/fp16 autocast on CUDA


def add_input_channels(model: UNetRes, extra: int) -> UNetRes:
    """Grow the head conv by `extra` input channels with zero weights (output unchanged)."""
    head = model.m_head
    new = nn.Conv2d(head.in_channels + extra, head.out_channels, head.kernel_size,
                    head.stride, head.padding, bias=head.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, : head.in_channels] = head.weight
        if head.bias is not None:
            new.bias.copy_(head.bias)
    model.m_head = new
    model.in_nc += extra
    return model


def build_model(spec: TrainSpec) -> UNetRes:
    if spec.checkpoint:
        model, layout = load_drunet(spec.checkpoint)
        model.requires_grad_(True).train()
        if layout["in_nc"] == 2:
            add_input_channels(model, 1)
    else:
        torch.manual_seed(spec.seed)
        nc = (16, 32, 64, 128) if spec.tiny else (64, 128, 256, 512)
        model = UNetRes(in_nc=3, out_nc=1, nc=nc, nb=1 if spec.tiny else 4)
    return model


class SimCrops(torch.utils.data.IterableDataset):
    """Endless random crops from freshly simulated screens; worker-sharded, seeded."""

    def __init__(self, sim: HintSimSpec, spec: TrainSpec, seed_offset: int = 0) -> None:
        self.sim, self.spec, self.off = sim, spec, seed_offset

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng((self.spec.seed, wid))
        i = wid
        c = self.spec.crop
        while True:
            s = make_sample(self.sim, self.off + i)
            i += nw
            _, h, w = s["x"].shape
            for _ in range(self.spec.crops_per_sample):
                y0, x0 = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1))
                yield (torch.from_numpy(s["x"][:, y0 : y0 + c, x0 : x0 + c].copy()),
                       torch.from_numpy(s["y"][:, y0 : y0 + c, x0 : x0 + c].copy()))


def _device(want: str) -> str:
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return want


def train(spec: TrainSpec, sim: HintSimSpec, out: Path, log=print) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = _device(spec.device)
    model = build_model(spec).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, spec.steps)
    dl = torch.utils.data.DataLoader(SimCrops(sim, spec), batch_size=spec.batch,
                                     num_workers=spec.workers, pin_memory=dev == "cuda",
                                     persistent_workers=spec.workers > 0)
    amp = spec.amp and dev == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=amp and dtype == torch.float16)
    t0, run = time.monotonic(), 0.0
    for step, (x, y) in enumerate(dl, 1):
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        if not spec.use_map:
            x[:, 2:] = 0
        with torch.autocast(dev, dtype=dtype, enabled=amp):
            loss = nn.functional.l1_loss(model(x).float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        run = 0.98 * run + 0.02 * float(loss) if step > 1 else float(loss)
        if step % 50 == 0 or step == spec.steps:
            log(f"step {step}/{spec.steps} l1 {run:.4f} ({time.monotonic() - t0:.0f}s)")
        if step >= spec.steps:
            break
    path = out / ("with_map.pth" if spec.use_map else "no_map.pth")
    torch.save(model.state_dict(), path)
    (out / f"{path.stem}.json").write_text(json.dumps({"train": asdict(spec),
                                                       "sim": asdict(sim)}, indent=1))
    return path


# ------------------------------------------------------------------ evaluation (G1c)
def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ocr_line(img: np.ndarray, box: tuple[int, int, int, int], dark_text: bool) -> str | None:
    """OCR one text line from a restored [0,1] image; None if tesseract is unavailable."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    x0, y0, x1, y1 = box
    pad = max(3, (y1 - y0) // 3)
    crop = img[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad]
    a = (np.clip(crop, 0, 1) * 255).astype(np.uint8)
    if not dark_text:
        a = 255 - a
    im = Image.fromarray(a).resize((a.shape[1] * 2, a.shape[0] * 2), Image.LANCZOS)
    try:
        return " ".join(pytesseract.image_to_string(im, config="--psm 7").split())
    except pytesseract.TesseractNotFoundError:
        return None


@torch.inference_mode()
def evaluate(ckpt: Path, sim: HintSimSpec, seeds: range, use_map: bool, device: str = "auto"
             ) -> dict:
    """PSNR and per-tier CER of one checkpoint on held-out simulated screens."""
    dev = _device(device)
    model, _ = load_drunet(ckpt, dev)
    psnr, errs, chars = [], {}, {}
    ocr_ok = True
    for sd in seeds:
        s = make_sample(sim, sd)
        x = s["x"].copy()
        if not use_map:
            x[2:] = 0
        r = model(torch.from_numpy(x)[None].to(dev))[0, 0].float().clamp(0, 1).cpu().numpy()
        mse = float(np.mean((r - s["y"][0]) ** 2))
        psnr.append(10 * np.log10(1.0 / max(mse, 1e-12)))
        dark_text = float(np.median(s["y"])) > 0.5
        for ln in s["lines"]:
            got = ocr_line(r, ln["box"], dark_text) if ocr_ok else None
            if got is None:
                ocr_ok = False
                continue
            errs[ln["tier"]] = errs.get(ln["tier"], 0) + levenshtein(got, ln["text"])
            chars[ln["tier"]] = chars.get(ln["tier"], 0) + len(ln["text"])
    out = {"checkpoint": str(ckpt), "map": use_map, "screens": len(seeds),
           "psnr_db": round(float(np.mean(psnr)), 2)}
    if ocr_ok:
        out["cer"] = {t: round(errs[t] / chars[t], 4) for t in sorted(errs)}
    return out
