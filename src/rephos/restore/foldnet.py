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

import copy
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
from rephos.restore.recordings import RecordingLibrary
from rephos.restore.screens import ScreenLibrary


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
    # channels last: ~15 % faster convolutions on a 4-core CPU, same numbers to 1e-6
    return model.to(device, memory_format=torch.channels_last).eval()


@dataclass
class FoldTrainSpec:
    steps: int = 8000
    batch: int = 8
    crop: tuple[int, int] = (160, 128)   # rows x bins seen per sample (stats: whole frame)
    slices: int = 4
    pool: int = 600              # whole frames kept (split across workers); each draw gets
    refresh: int = 1             # fresh noise + crop. New frames per step (per worker)
    lr: float = 1e-3
    width: int = 16
    seed: int = 0
    threads: int = 0             # 0 = torch default
    init: str | None = None      # start from this checkpoint (fine-tune)
    device: str = "cpu"          # "cuda" to train on a GPU
    workers: int = 0             # processes simulating screens (0 = in the training loop)
    # readability: a frozen character reader scores the output's characters (0 = off)
    read_weight: float = 0.05
    reader: str | None = None    # reader checkpoint; None = train one first (saved beside out)
    reader_steps: int = 1500
    screens: str | None = None   # folder of real screenshots (rephos.restore.screens)
    screens_share: float = 0.6   # share of training screens taken from it
    screens_holdout: float = 0.2  # share of its apps left out, for testing
    recordings: str | None = None  # folder of real recordings (rephos.restore.recordings)
    recordings_share: float = 0.5  # share of all training frames taken from it
    simple: float = 0.35         # share of the drawn screens that are plain patterns, big text
    average: float = 0.999       # the saved weights are a running mean over ~1/(1-x) steps
    small_text: float = 32.0     # text below this size (px) weighs up to 4x (0 = off)


def _sample(rng: np.random.Generator, fr, spec: FoldTrainSpec, sim: FoldSimSpec):
    """One training crop: (input, target, weight, chars). chars (n, 6) = [x0, y0, x1, y1,
    label, mirrored] of the characters fully inside the crop, on its target grid."""
    sl = fr.slices if fr.slices is not None else noisy_slices(rng, fr.clean, spec.slices, sim)
    stats = frame_stats(sl.mean(axis=0))                     # whole-frame scaling
    h, nb = fr.clean.shape
    ch, cw = spec.crop
    r0 = int(rng.integers(0, h - ch + 1))
    c0 = int(rng.integers(0, nb - cw + 1))
    x = model_input(sl[:, r0:r0 + ch, c0:c0 + cw], fr.bin_px, stats)[0]
    cs = slice(OUT_UP * c0, OUT_UP * (c0 + cw))
    y = fr.target[r0:r0 + ch, cs]
    w = fr.weight[r0:r0 + ch, cs] if fr.weight is not None else np.ones_like(y)
    chars = np.zeros((0, 6), np.float32)
    if fr.chars is not None and len(fr.chars):
        c = fr.chars.copy()
        c[:, [1, 3]] -= OUT_UP * c0
        c[:, [2, 4]] -= r0
        tw = OUT_UP * cw
        inside = ((c[:, 1] >= 0) & (c[:, 3] <= tw) & (c[:, 2] >= 0) & (c[:, 4] <= ch)
                  & (c[:, 4] - c[:, 2] >= 6) & (c[:, 3] - c[:, 1] >= 3))   # readable at all
        c = c[inside]
        chars = np.c_[c[:, 1:5], c[:, 0], np.zeros(len(c))].astype(np.float32)
    if rng.random() < 0.5:                                   # leaks have no handedness
        x, y, w = x.flip(-1), y[:, ::-1], w[:, ::-1]
        tw = OUT_UP * cw
        chars[:, [0, 2]] = tw - chars[:, [2, 0]]
        chars[:, 5] = 1.0
    return (x, torch.from_numpy(np.ascontiguousarray(y))[None],
            torch.from_numpy(np.ascontiguousarray(w))[None], torch.from_numpy(chars))


class _Stream(torch.utils.data.IterableDataset):
    """Endless training crops from a pool of simulated screens, refreshed as it goes. With
    DataLoader workers each worker keeps its own pool and seed."""

    def __init__(self, spec: FoldTrainSpec, sim: FoldSimSpec) -> None:
        self.spec, self.sim = spec, sim

    def __iter__(self):
        spec, sim = self.spec, self.sim
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng([spec.seed, wid])
        glyphs = spec.read_weight > 0 or spec.small_text > 0
        library = (ScreenLibrary(spec.screens, test_share=spec.screens_holdout)
                   if spec.screens else None)
        real = RecordingLibrary(spec.recordings) if spec.recordings else None

        def frame():
            while True:
                if real is not None and rng.random() < spec.recordings_share:
                    return real.draw(rng, spec.slices)
                fr = make_frame(rng, sim, bins=(max(spec.crop[1], 128), 320), glyphs=glyphs,
                                small_text=spec.small_text or 1.0, screens=library,
                                screens_share=spec.screens_share, simple=spec.simple)
                if fr.clean.shape[0] >= spec.crop[0]:
                    return fr
        pool = [frame() for _ in range(max(8, spec.pool // nw))]
        n = 0
        while True:
            yield _sample(rng, pool[int(rng.integers(len(pool)))], spec, sim)
            n += 1
            if n % spec.batch == 0:
                for _ in range(spec.refresh):
                    pool[int(rng.integers(len(pool)))] = frame()


def _collate(items):
    x, y, w, c = zip(*items, strict=True)
    chars = torch.cat([torch.cat([torch.full((len(ci), 1), float(i)), ci], 1)
                       for i, ci in enumerate(c)])
    return torch.stack(x), torch.stack(y), torch.stack(w), chars   # chars: b, x0..y1, lab, mir


def _reader_for(spec: FoldTrainSpec, sim: FoldSimSpec, out: Path, log):
    from rephos.restore.charreader import load_reader, save_reader, train_reader

    if spec.reader and Path(spec.reader).exists():
        return load_reader(spec.reader, spec.device)
    rng = np.random.default_rng([spec.seed, 999])
    t0 = time.time()
    frames = [make_frame(rng, sim, glyphs=True) for _ in range(300)]
    log(f"reader: {sum(len(f.chars) for f in frames)} characters from 300 screens "
        f"in {time.time() - t0:.0f} s")
    model = train_reader(frames, steps=spec.reader_steps, device=spec.device, seed=spec.seed,
                         log=log)
    path = Path(spec.reader) if spec.reader else out.with_name(out.stem + "_reader.pt")
    save_reader(model, path)
    log(f"reader saved to {path}")
    return model


def train_foldnet(spec: FoldTrainSpec, out: str | Path, sim: FoldSimSpec | None = None,
                  log=print) -> FoldNet:
    from rephos.restore.charreader import crop_glyphs

    sim = sim or FoldSimSpec()
    if spec.threads:
        torch.set_num_threads(spec.threads)
    torch.manual_seed(spec.seed)
    dev = torch.device(spec.device)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reader = None
    if spec.read_weight > 0:
        reader = _reader_for(spec, sim, out, log)
        for p in reader.parameters():
            p.requires_grad_(False)
    loader = torch.utils.data.DataLoader(
        _Stream(spec, sim), batch_size=spec.batch, num_workers=spec.workers,
        collate_fn=_collate, persistent_workers=spec.workers > 0,
        pin_memory=dev.type == "cuda", prefetch_factor=4 if spec.workers else None)
    batches = iter(loader)
    model = (load_foldnet(spec.init, spec.device).train() if spec.init
             else FoldNet(spec.slices, spec.width).to(dev))
    log(f"FoldNet {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params on {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, spec.lr, total_steps=spec.steps,
                                                pct_start=0.05)
    # single checkpoints swing a lot from one kind of screen to another; their mean does not
    mean = copy.deepcopy(model).eval().requires_grad_(False)
    run, run_read, run_acc = 0.0, 0.0, 0.0
    for step in range(1, spec.steps + 1):
        x, y, w, chars = (t.to(dev, non_blocking=True) for t in next(batches))
        if step == 1:
            log(f"first batch after {time.time() - t0:.0f} s")
        pred = model(x)
        # content is sparse: plain L1 settles on "all background", so content weighs more
        # (small text more still); the L2 term keeps faint strokes from rounding to 0; the
        # gradient term rewards edges
        wgt = (1.0 + 4.0 * y) * w
        loss = ((wgt * (pred - y).abs()).mean() + 2.0 * F.mse_loss(pred, y)
                + F.l1_loss(pred.diff(dim=-1), y.diff(dim=-1))
                + F.l1_loss(pred.diff(dim=-2), y.diff(dim=-2)))
        read = torch.zeros((), device=dev)
        if reader is not None and len(chars):
            boxes, lab, mir = chars[:, :5], chars[:, 5].long(), chars[:, 6] > 0.5
            if len(boxes) > 256:
                keep = torch.randperm(len(boxes), device=dev)[:256]
                boxes, lab, mir = boxes[keep], lab[keep], mir[keep]
            with torch.no_grad():                   # only characters the target itself shows
                ok = reader(crop_glyphs(y, boxes, mir)).argmax(1) == lab
            if ok.any():
                logits = reader(crop_glyphs(pred, boxes[ok], mir[ok]))
                read = F.cross_entropy(logits, lab[ok])
                acc = (logits.argmax(1) == lab[ok]).float().mean().item()
                run_acc = acc if step == 1 else 0.98 * run_acc + 0.02 * acc
            ramp = min(1.0, step / max(1.0, 0.2 * spec.steps))
            loss = loss + spec.read_weight * ramp * read
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        keep_share = min(spec.average, step / (step + 10))      # short memory at the start
        with torch.no_grad():
            for a, b in zip(mean.parameters(), model.parameters(), strict=True):
                a.lerp_(b, 1.0 - keep_share)
        run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
        run_read = read.item() if step == 1 else 0.98 * run_read + 0.02 * read.item()
        if step % 100 == 0 or step == spec.steps:
            log(f"step {step}/{spec.steps}  loss {run:.4f}  read {run_read:.3f} "
                f"(reads {100 * run_acc:.0f}% of characters)  {time.time() - t0:.0f} s")
        if step % 500 == 0 or step == spec.steps:
            torch.save({"arch": {"slices": model.slices, "width": model.width,
                                 "depth": model.depth},
                        "state": mean.state_dict(), "train": asdict(spec), "sim": asdict(sim)},
                       out)
    out.with_suffix(".json").write_text(json.dumps({"train": asdict(spec), "sim": asdict(sim)},
                                                   indent=1))
    return mean
