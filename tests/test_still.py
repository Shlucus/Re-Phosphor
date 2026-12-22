"""rephos live --still: a leak far below the noise, a drifting receiver, lost samples."""

from __future__ import annotations

import numpy as np
import pytest

from rephos.live import LiveConfig, run_still
from rephos.live.still import CarrierFinder, find_steady_blanking

FS, FREQ, H = 1.0e6, 280.2e6, 7
HT, VT, W, HGT = 1056, 628, 800, 600


def screen() -> np.ndarray:
    s = np.zeros((HGT, W))
    s[80:250, 100:380] = 1
    s[330:520, 450:700] = 1
    return s


def leak(seconds: float, snr_db: float, seed: int = 0, clock_ppm: float = -4.0, tuner_hz: float = 150.0,
         drift: float = 2.0, spur: float = 0.0) -> np.ndarray:
    """Complex samples of a still screen on harmonic H; drift in Hz/s."""
    n = int(FS * seconds)
    t = np.arange(n) / FS
    pclk = 40e6 * (1 + clock_ppm * 1e-6)
    cycles = pclk * H * t + drift / 2 * t * t          # turns of the tone at the antenna
    px = (cycles / H + 12345.6) % (HT * VT)
    y, x = np.divmod(px.astype(np.int64), HT)
    amp = np.full(n, 0.2 + 0.5j)
    act = (x < W) & (y < HGT)
    amp[act] = np.where(screen()[y[act], x[act]] > 0, 1.0 - 0.3j, 0.4 + 0.1j)
    turn = (H * pclk - FREQ + tuner_hz) * t + drift / 2 * t * t
    rng = np.random.default_rng(seed)
    noise = 10 ** (-snr_db / 20) / np.sqrt(2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    out = amp * np.exp(2j * np.pi * (turn % 1)) + noise
    if spur:
        out += spur * np.exp(2j * np.pi * ((H * 40e6 - FREQ + 5400.0) * t))
    return out


class Source:
    realtime = False

    def __init__(self, x: np.ndarray, lose: tuple[int, int] | None = None) -> None:
        v = np.empty(2 * len(x), np.float32)
        v[0::2], v[1::2] = x.real, x.imag
        self.data = np.clip(np.round(v * 9 + 127.5), 0, 255).astype(np.uint8)
        self.lose, self.last_gap_bytes = lose, 0

    def chunks(self, nbytes: int):
        for j in range(len(self.data) // nbytes):
            if self.lose and self.lose[0] <= j < self.lose[1]:
                self.last_gap_bytes += nbytes
                continue
            yield self.data[j * nbytes:(j + 1) * nbytes].tobytes()
            self.last_gap_bytes = 0


class Keep:
    def __init__(self) -> None:
        self.frames = []

    def show(self, g: np.ndarray) -> bool:
        self.frames.append(g)
        return True


def match(g: np.ndarray) -> float:
    cols = np.linspace(0, W, g.shape[1] + 1).astype(int)
    want = np.add.reduceat(screen(), cols[:-1], axis=1) / np.diff(cols)
    return float(np.corrcoef(g.astype(float).ravel(), want.ravel())[0, 1])


def run(x: np.ndarray, **kw) -> tuple:
    keep = Keep()
    folder = run_still(LiveConfig(rate_sps=FS), Source(x, **kw), [keep], FREQ, 12.0, log=lambda m: None)
    return folder, keep.frames


def test_picture_far_below_the_noise():
    folder, frames = run(leak(12, -17))
    assert folder.agreement() > 0.5
    assert match(frames[-1]) > 0.8


def test_lost_samples_do_not_break_it():
    _, frames = run(leak(12, -12), lose=(22, 27))
    assert match(frames[-1]) > 0.8


def test_noise_alone_does_not_agree_with_itself():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(int(9 * FS)) + 1j * rng.standard_normal(int(9 * FS))
    folder, _ = run(x)
    assert folder.agreement() < 0.3


def test_a_stronger_tone_from_another_device_is_not_taken():
    f = CarrierFinder(FS, FREQ, 40e6, HT)
    x = leak(3, -8, spur=3.0)
    for a in range(3):
        f.push(x[int(a * FS):int((a + 1) * FS)])
    tone, score = f.find()
    assert abs(tone - (H * 40e6 * (1 - 4e-6) - FREQ + 150)) < 15
    assert score > 12


def test_tuned_where_no_harmonic_is():
    with pytest.raises(ValueError, match="tune near 280"):
        CarrierFinder(FS, 262e6, 40e6, HT)


def test_blanking_is_found_whatever_the_picture():
    rng = np.random.default_rng(1)
    img = rng.random((VT, 40)) + 1j * rng.random((VT, 40))
    img[HGT:], img[:, 30:] = 0.5 + 0.2j, 0.5 + 0.2j
    assert find_steady_blanking(np.roll(img, (100, 7), (0, 1)), 1 - W / HT, VT - HGT) == (100, 7)
