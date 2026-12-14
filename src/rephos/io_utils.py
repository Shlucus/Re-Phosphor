"""Frame / IQ read-write, SHA-256 hashing, JSON sidecars."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_CHUNK = 1 << 20


# ---------------------------------------------------------------- hashing
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def git_sha(repo: Path | None = None) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=5
        )
        sha = out.stdout.strip()
        if not sha:
            return None
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, timeout=5
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------- json + sidecars
def write_json(path: str | Path, obj: Any) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def sidecar_path(out_dir: Path, stage: str) -> Path:
    return out_dir / f"{stage}_meta.json"


def write_sidecar(
    out_dir: Path,
    stage: str,
    version: str,
    input_hashes: list[str],
    params: dict,
    timing_s: float,
    outputs: list[Path],
    notes: str = "",
    cache_key: str | None = None,
    extra: dict | None = None,
) -> dict:
    """`<stage>_meta.json`: {stage, version, input_hashes[], params{}, timing_s, notes} + outputs."""
    meta = {
        "stage": stage,
        "version": version,
        "input_hashes": input_hashes,
        "params": params,
        "timing_s": round(timing_s, 4),
        "notes": notes,
        "cache_key": cache_key,
        "outputs": [{"path": p.name, "sha256": sha256_file(p)} for p in outputs],
    }
    if extra:
        meta.update(extra)
    write_json(sidecar_path(out_dir, stage), meta)
    return meta


# ---------------------------------------------------------------- IQ (.cf32 = interleaved float32 I/Q)
class CU8View:
    """Lazy complex64 view of an rtl_sdr `.cu8` file (interleaved uint8 I/Q, centre 127.5).

    Slicing converts only the requested samples, so multi-GB captures never load fully.
    """

    def __init__(self, path: str | Path) -> None:
        self._raw = np.memmap(path, dtype=np.uint8, mode="r")
        self._n = self._raw.size // 2

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, sl: slice) -> np.ndarray:
        start, stop, step = sl.indices(self._n)
        if step != 1:
            raise ValueError("CU8View supports contiguous slices only")
        raw = np.asarray(self._raw[2 * start : 2 * stop], dtype=np.float32)
        return ((raw[0::2] - 127.5) + 1j * (raw[1::2] - 127.5)).astype(np.complex64) / 127.5


def read_iq(path: str | Path, mmap: bool = True):
    """Open IQ by extension: `.cf32` (complex64) or `.cu8` (rtl_sdr uint8 I/Q)."""
    if Path(path).suffix.lower() == ".cu8":
        return CU8View(path)
    return np.memmap(path, dtype=np.complex64, mode="r") if mmap else np.fromfile(path, np.complex64)


def iter_iq(path: str | Path, chunk: int) -> Iterator[np.ndarray]:
    data = read_iq(path)
    for i in range(0, len(data), chunk):
        yield np.asarray(data[i : i + chunk])


def write_iq(path: str | Path, samples: np.ndarray | Iterable[np.ndarray]) -> int:
    n = 0
    with open(path, "wb") as f:
        for block in [samples] if isinstance(samples, np.ndarray) else samples:
            block = np.ascontiguousarray(block, dtype=np.complex64)
            f.write(block.tobytes())
            n += block.size
    return n


# ---------------------------------------------------------------- frames
def frame_name(idx: int, src: int, ext: str) -> str:
    """Monotonic index + source frame id so provenance is traceable end to end (3.2)."""
    return f"frame_{idx:06d}_src{src:06d}.{ext}"


def magnitude(frame: np.ndarray) -> np.ndarray:
    """(H,W) -> itself; (2,H,W) I/Q -> |I + jQ|."""
    if frame.ndim == 3 and frame.shape[0] == 2:
        return np.hypot(frame[0], frame[1]).astype(np.float32)
    return frame.astype(np.float32, copy=False)


def to_uint16(img: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """Robust (0.5-99.5 pct) linear stretch to 16-bit for previews."""
    img = np.asarray(img, dtype=np.float64)
    lo = np.percentile(img, 0.5) if lo is None else lo
    hi = np.percentile(img, 99.5) if hi is None else hi
    scale = 65535.0 / (hi - lo) if hi > lo else 0.0
    return np.clip((img - lo) * scale, 0, 65535).astype(np.uint16)


def write_png16(path: str | Path, img: np.ndarray) -> None:
    Image.fromarray(to_uint16(img)).save(path)


def read_frame(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32, copy=False)
    return np.asarray(Image.open(path), dtype=np.float32)
