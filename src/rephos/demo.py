"""Side-by-side demo image of a run: original | raw frame | stacked | restored."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rephos.config import Config
from rephos.io_utils import magnitude
from rephos.pipeline import stage_dir


def _u8(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, [0.5, 99.5])
    return np.clip((a - lo) / (hi - lo + 1e-12) * 255, 0, 255).astype(np.uint8)


def montage(cfg: Config, original: Path | None = None, crop: tuple[int, int] | None = None) -> Path:
    run = Path(cfg.run.runs_dir) / cfg.run.name
    panels: list[tuple[str, np.ndarray]] = []
    if original and Path(original).is_file():
        panels.append(("original screen", np.asarray(Image.open(original).convert("L"))))
    frames = sorted(stage_dir(run, "raster").glob("frame_*.npy"))
    if frames:
        panels.append(("raw capture (1 frame)", _u8(magnitude(np.load(frames[0])))))
    st = stage_dir(run, "stack") / "stacked.npy"
    if st.is_file():
        panels.append(("stacked", _u8(np.load(st))))
    rs = stage_dir(run, "restore") / "restored.png"
    if rs.is_file():
        panels.append(("restored (DRUNet)", np.asarray(Image.open(rs).convert("L"))))
    if not panels:
        raise FileNotFoundError(f"nothing to show in {run}: run the pipeline first")
    h, w = panels[-1][1].shape
    if crop:
        w, h = min(w, crop[0]), min(h, crop[1])
    font = ImageFont.load_default(size=max(14, h // 30))
    bar = font.size + 12
    tiles = []
    for name, a in panels:
        im = Image.fromarray(a[:h, :w]).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, w, bar], fill=(0, 0, 0))
        d.text((8, 5), name, fill=(255, 210, 0), font=font)
        tiles.append(im)
    cols = 2 if len(tiles) > 1 else 1
    rows = -(-len(tiles) // cols)
    gap = 8
    out = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), (40, 40, 40))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    path = run / "demo.png"
    out.save(path)
    return path
