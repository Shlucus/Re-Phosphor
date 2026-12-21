"""Small restore network for the live fold, its trainer and inference.

Input: the fold view, with frame-locked interference taken out (live.folder.deinterfere), on the pixel
grid (each bin held across the pixels it covers), robustly normalised (foldsim.normalise), plus
one constant channel with log2 of the bin width in pixels, so one network serves any sample
rate and video mode. Output: content-vs-background map in
[0, 1] (see foldsim).

Size: a 4-level U-Net, ~0.47 M parameters (width 16), plain 3x3 convs. An 800x600 view takes
~0.2 s on 4 laptop CPU cores and a few ms on a GPU; float32 throughout, no custom ops.

Train (CPU is fine, ~1 h for a usable model; a GPU is ~20x faster):
    rephos train-fold --steps 6000 --out checkpoints/foldnet.pt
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

from rephos.restore.foldsim import FoldSimSpec, add_noise, make_pair, normalise


def _block(ci: int, co: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(ci, co, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
                         nn.Conv2d(co, co, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True))


class FoldNet(nn.Module):
    def __init__(self, width: int = 16, depth: int = 4) -> None:
        super().__init__()
        ch = [width * 2 ** min(i, 3) for i in range(depth)]          # 16 32 64 128
        self.width, self.depth = width, depth
        self.enc = nn.ModuleList()
        self.down = nn.ModuleList()
        ci = 2
        for i, c in enumerate(ch):
            self.enc.append(_block(ci, c))
            if i < depth - 1:
                self.down.append(nn.Conv2d(c, c, 2, 2))
            ci = c
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(depth - 2, -1, -1):
            self.up.append(nn.Conv2d(ch[i + 1], ch[i], 1))
            self.dec.append(_block(2 * ch[i], ch[i]))
        self.head = nn.Conv2d(ch[0], 1, 1)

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
        for up, dec in zip(self.up, self.dec, strict=True):
            s = skips.pop()
            x = F.interpolate(up(x), size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, s], 1))
        return self.head(x)              # linear: a saturated sigmoid stalls training


def model_input(view: np.ndarray, bin_px: float) -> torch.Tensor:
    """(H, W) fold view on the pixel grid -> (1, 2, H, W) network input."""
    v = torch.from_numpy(normalise(view))
    b = torch.full_like(v, math.log2(max(bin_px, 1.0)) / 4)
    return torch.stack([v, b])[None]


@torch.no_grad()
def restore_view(model: FoldNet, view: np.ndarray, bin_px: float) -> np.ndarray:
    """Fold view on the pixel grid -> content map in [0, 1], same shape."""
    h, w = view.shape
    m = model.multiple
    ph, pw = (-h) % m, (-w) % m
    x = model_input(np.pad(view, ((0, ph), (0, pw)), mode="edge"), bin_px)
    x = x.to(next(model.parameters()).device)
    return model(x)[0, 0, :h, :w].clamp(0, 1).float().cpu().numpy()


def to_pixel_grid(fold_img: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    """(rows, bins) cropped fold image -> ((rows, width) pixel-grid view, bin width in px).
    Each bin is held across the pixels it covers, as the simulator does."""
    bins = fold_img.shape[1]
    idx = np.minimum((np.arange(width) * bins / width).astype(np.int64), bins - 1)
    return fold_img[:, idx].astype(np.float32), width / bins


def load_foldnet(path: str | Path, device: str = "cpu") -> FoldNet:
    ck = torch.load(path, map_location=device, weights_only=True)
    model = FoldNet(**ck["arch"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval()


@dataclass
class FoldTrainSpec:
    steps: int = 6000
    batch: int = 12
    patch: tuple[int, int] = (96, 192)
    pool: int = 4000            # clean pairs kept; each draw gets fresh noise
    refresh: int = 8            # new clean pairs per step
    lr: float = 1e-3
    width: int = 16
    seed: int = 0
    threads: int = 0            # 0 = torch default
    init: str | None = None     # start from this checkpoint (fine-tune) instead of random


def train_foldnet(spec: FoldTrainSpec, out: str | Path, sim: FoldSimSpec | None = None,
                  log=print) -> FoldNet:
    sim = sim or FoldSimSpec()
    if spec.threads:
        torch.set_num_threads(spec.threads)
    rng = np.random.default_rng(spec.seed)
    torch.manual_seed(spec.seed)
    h, w = spec.patch
    t0 = time.time()
    pool = [make_pair(rng, h, w, sim) for _ in range(spec.pool)]
    log(f"pool of {spec.pool} clean pairs in {time.time() - t0:.0f} s")
    model = load_foldnet(spec.init).train() if spec.init else FoldNet(spec.width)
    log(f"FoldNet {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params")
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, spec.lr, total_steps=spec.steps,
                                                pct_start=0.05)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run = 0.0
    for step in range(1, spec.steps + 1):
        for _ in range(spec.refresh):
            pool[int(rng.integers(len(pool)))] = make_pair(rng, h, w, sim)
        xs, ys = [], []
        for j in rng.integers(len(pool), size=spec.batch):
            view, target, bin_px = pool[j]
            if rng.random() < 0.5:                         # mirror: leaks have no handedness
                view, target = view[:, ::-1], target[:, ::-1]
            xs.append(model_input(add_noise(rng, view, bin_px, sim), bin_px)[0])
            ys.append(torch.from_numpy(np.ascontiguousarray(target))[None])
        x, y = torch.stack(xs), torch.stack(ys)
        pred = model(x)
        # content is sparse (most pixels are background): plain L1 settles on "all background",
        # so content pixels weigh more, and an L2 term keeps faint strokes from rounding to 0
        wgt = 1.0 + 4.0 * y
        loss = (wgt * (pred - y).abs()).mean() + 2.0 * F.mse_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
        if step % 100 == 0 or step == spec.steps:
            log(f"step {step}/{spec.steps}  loss {run:.4f}  {time.time() - t0:.0f} s")
        if step % 500 == 0 or step == spec.steps:
            torch.save({"arch": {"width": model.width, "depth": model.depth},
                        "state": model.state_dict(),
                        "train": asdict(spec), "sim": asdict(sim)}, out)
    (out.with_suffix(".json")).write_text(json.dumps({"train": asdict(spec), "sim": asdict(sim)},
                                                     indent=1))
    return model.eval()
