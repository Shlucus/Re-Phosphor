"""FoldNet: restore network for the live fold, its trainer and inference.

Input: K short averages ("slices") of the fold, on the fold's own bin grid (rows x bins, one
bin = a few screen pixels), all scaled by the same robust whole-frame statistics, plus one
constant channel with log2 of the bin width in pixels. Seeing slices instead of one average
lets the network outvote what plain averaging smears in: sparkles that hit one slice, and
interference stripes that crawl from slice to slice. Whole-frame scaling plus a global-context
branch let it tell a big block from the background (a checkerboard square is not "empty").

Output: content-vs-background map in [0, 1], OUT_UP columns per bin (sub-bin detail), resized
to the screen width. 0 = the screen's dominant grey, 1 = strongest contrast: polarity-free,
so dark-on-light and light-on-dark screens restore the same way.

Size: 4-level U-Net, ~0.5 M parameters. Working on the bin grid instead of the pixel grid
makes it ~4x cheaper than running at screen resolution: an 800x600 RTL view (600 x 200 bins)
takes ~0.1 s on 4 laptop CPU cores, a few ms on a GPU.

Train (CPU works, ~1 h for a usable model; a GPU is ~20x faster):
    rephos train-fold --steps 8000 --out checkpoints/foldnet.pt
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rephos.restore.foldsim import OUT_UP, FoldSimSpec, make_frame, noisy_slices


def _block(ci: int, co: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(ci, co, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
                         nn.Conv2d(co, co, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True))


class FoldNet(nn.Module):
    def __init__(self, slices: int = 4, width: int = 16, depth: int = 4) -> None:
        super().__init__()
        ch = [width * 2 ** i for i in range(depth)]                # 16 32 64 128
        self.slices, self.width, self.depth = slices, width, depth
        self.enc = nn.ModuleList()
        self.down = nn.ModuleList()
        ci = slices + 2                    # slices, their mean, log2(bin px)
        for i, c in enumerate(ch):
            self.enc.append(_block(ci, c))
            if i < depth - 1:
                self.down.append(nn.Conv2d(c, c, 2, 2))
            ci = c
        self.glob = nn.Sequential(nn.Linear(ch[-1], ch[-1]), nn.LeakyReLU(0.1, inplace=True))
        self.mix = nn.Conv2d(2 * ch[-1], ch[-1], 1)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(depth - 2, -1, -1):
            self.up.append(nn.Conv2d(ch[i + 1], ch[i], 1))
            self.dec.append(_block(2 * ch[i], ch[i]))
        self.head = nn.Conv2d(ch[0], OUT_UP, 3, 1, 1)

    @property
    def multiple(self) -> int:
        return 2 ** (self.depth - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x)
            if i < len(self.down):
                skips.append(x)
                x = self.down[i](x)
        g = self.glob(x.mean(dim=(2, 3)))[:, :, None, None].expand_as(x)
        x = self.mix(torch.cat([x, g], 1))
        for up, dec in zip(self.up, self.dec, strict=True):
            s = skips.pop()
            x = F.interpolate(up(x), size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, s], 1))
        y = self.head(x)                                           # (B, OUT_UP, H, bins)
        b, r, h, w = y.shape
        return y.permute(0, 2, 3, 1).reshape(b, 1, h, w * r)       # sub-bin columns


def frame_stats(mean: np.ndarray) -> tuple[float, float]:
    """(median, span) of a whole fold frame: the one scaling every slice shares."""
    lo, med, hi = np.percentile(mean[:: max(1, mean.shape[0] // 160)], [1, 50, 99])
    return float(med), max(float(hi - lo), 0.02 * abs(float(med)), 1e-6)


def model_input(slices: np.ndarray, bin_px: float, stats: tuple[float, float] | None = None
                ) -> torch.Tensor:
    """(K, H, bins) slices -> (1, K + 2, H, bins) network input."""
    mean = slices.mean(axis=0)
    med, span = stats or frame_stats(mean)
    x = np.clip((np.concatenate([slices, mean[None]]) - med) / span, -8.0, 8.0)
    b = np.full((1,) + mean.shape, math.log2(max(bin_px, 1.0)) / 4, np.float32)
    return torch.from_numpy(np.concatenate([x.astype(np.float32), b]))[None]


@torch.no_grad()
def restore_slices(model: FoldNet, slices: np.ndarray, bin_px: float,
                   width: int | None = None) -> np.ndarray:
    """(K, H, bins) slices of the cropped fold -> (H, width) content map in [0, 1].
    width: screen pixels per line (default: OUT_UP per bin)."""
    k, h, w = slices.shape
    if k != model.slices:            # fewer/more slices than trained: regroup to K
        groups = np.array_split(np.arange(k), model.slices)
        slices = np.stack([slices[g].mean(axis=0) if len(g) else slices.mean(axis=0)
                           for g in groups])
    m = model.multiple
    ph, pw = (-h) % m, (-w) % m
    x = model_input(np.pad(slices, ((0, 0), (0, ph), (0, pw)), mode="edge"), bin_px)
    x = x.to(next(model.parameters()).device)
    y = model(x)[0, 0, :h, : OUT_UP * w].clamp(0, 1).float().cpu().numpy()
    if width and width != y.shape[1]:
        import cv2
        y = cv2.resize(y, (width, h), interpolation=cv2.INTER_AREA if width < y.shape[1]
                       else cv2.INTER_LINEAR)
    return y


def load_foldnet(path: str | Path, device: str = "cpu") -> FoldNet:
    ck = torch.load(path, map_location=device, weights_only=True)
    model = FoldNet(**ck["arch"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval()


@dataclass
class FoldTrainSpec:
    steps: int = 8000
    batch: int = 8
    crop: tuple[int, int] = (160, 128)   # rows x bins seen per sample (stats: whole frame)
    slices: int = 4
    pool: int = 600              # whole frames kept; each draw gets fresh noise + crop
    refresh: int = 1             # new frames per step
    lr: float = 1e-3
    width: int = 16
    seed: int = 0
    threads: int = 0             # 0 = torch default
    init: str | None = None      # start from this checkpoint (fine-tune)


def _sample(rng: np.random.Generator, fr, spec: FoldTrainSpec, sim: FoldSimSpec):
    sl = noisy_slices(rng, fr.clean, spec.slices, sim)
    stats = frame_stats(sl.mean(axis=0))                     # whole-frame scaling
    h, nb = fr.clean.shape
    ch, cw = spec.crop
    r0 = int(rng.integers(0, h - ch + 1))
    c0 = int(rng.integers(0, nb - cw + 1))
    x = model_input(sl[:, r0:r0 + ch, c0:c0 + cw], fr.bin_px, stats)[0]
    y = fr.target[r0:r0 + ch, OUT_UP * c0:OUT_UP * (c0 + cw)]
    if rng.random() < 0.5:                                   # leaks have no handedness
        x, y = x.flip(-1), y[:, ::-1]
    return x, torch.from_numpy(np.ascontiguousarray(y))[None]


def train_foldnet(spec: FoldTrainSpec, out: str | Path, sim: FoldSimSpec | None = None,
                  log=print) -> FoldNet:
    sim = sim or FoldSimSpec()
    if spec.threads:
        torch.set_num_threads(spec.threads)
    rng = np.random.default_rng(spec.seed)
    torch.manual_seed(spec.seed)
    t0 = time.time()

    def frame():
        while True:
            fr = make_frame(rng, sim, bins=(max(spec.crop[1], 128), 320))
            if fr.clean.shape[0] >= spec.crop[0]:
                return fr
    pool = [frame() for _ in range(spec.pool)]
    log(f"pool of {spec.pool} screens in {time.time() - t0:.0f} s")
    model = (load_foldnet(spec.init).train() if spec.init
             else FoldNet(spec.slices, spec.width))
    log(f"FoldNet {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params")
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, spec.lr, total_steps=spec.steps,
                                                pct_start=0.05)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run = 0.0
    for step in range(1, spec.steps + 1):
        for _ in range(spec.refresh):
            pool[int(rng.integers(len(pool)))] = frame()
        xs, ys = zip(*(_sample(rng, pool[j], spec, sim)
                       for j in rng.integers(len(pool), size=spec.batch)), strict=True)
        x, y = torch.stack(xs), torch.stack(ys)
        pred = model(x)
        # content is sparse: plain L1 settles on "all background", so content weighs more;
        # the L2 term keeps faint strokes from rounding to 0; the gradient term rewards edges
        wgt = 1.0 + 4.0 * y
        loss = ((wgt * (pred - y).abs()).mean() + 2.0 * F.mse_loss(pred, y)
                + F.l1_loss(pred.diff(dim=-1), y.diff(dim=-1))
                + F.l1_loss(pred.diff(dim=-2), y.diff(dim=-2)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
        if step % 100 == 0 or step == spec.steps:
            log(f"step {step}/{spec.steps}  loss {run:.4f}  {time.time() - t0:.0f} s")
        if step % 500 == 0 or step == spec.steps:
            torch.save({"arch": {"slices": model.slices, "width": model.width,
                                 "depth": model.depth},
                        "state": model.state_dict(), "train": asdict(spec), "sim": asdict(sim)},
                       out)
    out.with_suffix(".json").write_text(json.dumps({"train": asdict(spec), "sim": asdict(sim)},
                                                   indent=1))
    return model.eval()
