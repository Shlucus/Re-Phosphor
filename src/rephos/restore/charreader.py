"""Small frozen character reader, used only while training FoldNet.

Pixel losses let a restore model blur small text into a smooth smudge: the smudge is close in
L1 to the strokes it replaced. A reader trained on the target maps (what the screen really
shows) and frozen gives a second opinion: crop each simulated character out of the model's
output and ask the reader which character it is. Cross-entropy on its answer pushes the
model to keep the strokes that tell characters apart. Nothing of this runs at inference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rephos.restore.desktop import READER_CHARS

GLYPH = 24          # reader input: GLYPH x GLYPH crop of one character box
MARGIN = 0.15       # box grown by this fraction on each side before cropping


class CharReader(nn.Module):
    """(N, 1, GLYPH, GLYPH) content-map crops -> (N, len(READER_CHARS)) logits. ~0.15 M params."""

    def __init__(self) -> None:
        super().__init__()

        def conv(ci, co, s=1):
            return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1), nn.BatchNorm2d(co), nn.ReLU(True))
        self.f = nn.Sequential(conv(1, 32), conv(32, 32, 2), conv(32, 64), conv(64, 64, 2),
                               conv(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                               nn.Dropout(0.2), nn.Linear(128, len(READER_CHARS)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)


def crop_glyphs(img: torch.Tensor, boxes: torch.Tensor, flip: torch.Tensor | None = None,
                jitter: float = 0.0) -> torch.Tensor:
    """Differentiable crops. img (B, 1, H, W); boxes (N, 5) [batch index, x0, y0, x1, y1] in
    pixel-edge coordinates of img; flip (N,) bool: the image was mirrored, read it back
    unmirrored. Returns (N, 1, GLYPH, GLYPH)."""
    _, _, h, w = img.shape
    b = boxes[:, 0].long()
    x0, y0, x1, y1 = boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]
    mw, mh = (x1 - x0) * MARGIN, (y1 - y0) * MARGIN
    x0, x1, y0, y1 = x0 - mw, x1 + mw, y0 - mh, y1 + mh
    if jitter > 0:
        n = len(boxes)
        bw, bh = x1 - x0, y1 - y0
        dx, dy = (torch.rand(2, n, device=img.device) - 0.5) * 2 * jitter
        sc = 1 + (torch.rand(n, device=img.device) - 0.5) * 2 * jitter
        cx, cy = (x0 + x1) / 2 + dx * bw, (y0 + y1) / 2 + dy * bh
        x0, x1, y0, y1 = cx - sc * bw / 2, cx + sc * bw / 2, cy - sc * bh / 2, cy + sc * bh / 2
    theta = torch.zeros(len(boxes), 2, 3, device=img.device, dtype=img.dtype)
    sx = (x1 - x0) / w
    if flip is not None:
        sx = torch.where(flip, -sx, sx)
    theta[:, 0, 0] = sx
    theta[:, 0, 2] = (x0 + x1) / w - 1
    theta[:, 1, 1] = (y1 - y0) / h
    theta[:, 1, 2] = (y0 + y1) / h - 1
    out = img.new_empty(len(boxes), 1, GLYPH, GLYPH)
    for i in torch.unique(b).tolist():
        m = b == i
        grid = F.affine_grid(theta[m], [int(m.sum()), 1, GLYPH, GLYPH], align_corners=False)
        out[m] = F.grid_sample(img[i:i + 1].expand(int(m.sum()), -1, -1, -1), grid,
                               mode="bilinear", padding_mode="zeros", align_corners=False)
    return out


def _degrade(x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Mild blur, contrast change and noise, so the reader accepts a soft but correct glyph."""
    n = len(x)
    dev = x.device
    sig = torch.rand(n, generator=gen, device=dev) * 1.2 + 0.05
    k = torch.arange(-3, 4, device=dev, dtype=x.dtype)
    g = torch.exp(-(k[None] ** 2) / (2 * sig[:, None] ** 2))
    g = g / g.sum(1, keepdim=True)                                       # (n, 7)
    x = F.conv2d(F.pad(x, (3, 3, 0, 0), mode="replicate").transpose(0, 1),
                 g[:, None, None, :], groups=n).transpose(0, 1)
    x = F.conv2d(F.pad(x, (0, 0, 3, 3), mode="replicate").transpose(0, 1),
                 g[:, None, :, None], groups=n).transpose(0, 1)
    gain = 0.6 + 0.6 * torch.rand(n, 1, 1, 1, generator=gen, device=dev)
    noise = 0.08 * torch.rand(n, 1, 1, 1, generator=gen, device=dev)
    return (x * gain + noise * torch.randn(x.shape, generator=gen, device=dev)).clamp(0, 1.2)


def train_reader(frames, steps: int = 1500, batch: int = 512, device: str = "cpu",
                 seed: int = 0, log=print) -> CharReader:
    """Train on character crops of the frames' target maps (frames from make_frame(glyphs=True))."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tg = [torch.from_numpy(f.target)[None, None] for f in frames]
    ch = [f.chars for f in frames]
    have = [i for i, c in enumerate(ch) if len(c)]
    val = have[: max(1, len(have) // 10)]
    tr = have[len(val):] or have
    model = CharReader().to(device)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)

    def draw(ids, jitter):
        xs, ys = [], []
        per = max(1, batch // len(ids))
        for i in ids:
            c = ch[i][rng.integers(len(ch[i]), size=min(per, len(ch[i])))]
            bx = torch.from_numpy(np.c_[np.zeros(len(c)), c[:, 1:5]]).float().to(device)
            xs.append(crop_glyphs(tg[i].to(device), bx, jitter=jitter))
            ys.append(torch.from_numpy(c[:, 0]).long().to(device))
        return torch.cat(xs), torch.cat(ys)

    for step in range(1, steps + 1):
        ids = rng.choice(tr, size=min(32, len(tr)), replace=False)
        x, y = draw(ids, 0.1)
        loss = F.cross_entropy(model(_degrade(x)), y, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                xv, yv = draw(val, 0.0)
                acc = (model(xv).argmax(1) == yv).float().mean().item()
            model.train()
            log(f"reader step {step}/{steps}  loss {loss.item():.3f}  val acc {acc:.2f}")
    return model.eval()


def save_reader(model: CharReader, path: str | Path) -> None:
    torch.save({"state": model.state_dict(), "chars": READER_CHARS}, path)


def load_reader(path: str | Path, device: str = "cpu") -> CharReader:
    ck = torch.load(path, map_location=device, weights_only=True)
    m = CharReader()
    m.load_state_dict(ck["state"])
    return m.to(device).eval()
