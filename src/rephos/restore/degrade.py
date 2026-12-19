"""HDMI emanation forward model: screen image -> what an SDR records at a pixel-clock harmonic.

First version of the synthetic degradation generator (domain randomization comes next). It follows
the physics Deep-TEMPEST's simulator uses, computed directly at the harmonic instead of at the
bit rate, so a 1600x900 frame takes about a second instead of gigabytes of bit samples:

1. TMDS 8b/10b encode each channel (transition minimisation + DC balance with a per-line running
   disparity); blanking carries the control token 0b1101010100 (852).
2. The cable emits the bit transitions (differential pair, edge-dominated) of the three channels,
   summed. Bits go out LSB first at 10x the pixel clock.
3. The SDR tunes to `harmonic` x pixel clock. Because that is a whole multiple of the pixel rate,
   every pixel's 10 bits project onto the same 10 complex weights, so the baseband stream is one
   complex value per pixel: z[p] = sum_ch sum_b edge_ch,b[p] * exp(-j 2 pi harmonic b / 10).
4. Resample to the SDR rate (band-limited), add carrier offset/phase and complex noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from rephos.config import TargetConfig

# DVI/HDMI control tokens, indexed by (C1 << 1) | C0. Blank lanes carry C0C1 = 00 (852); the
# blue lane carries C0 = HSYNC, C1 = VSYNC.
CTRL_TOKENS = np.array([0b1101010100, 0b0010101011, 0b0101010100, 0b1010101011], np.int64)
CTRL_TOKEN = int(CTRL_TOKENS[0])
# HDMI video guard band (2 px before active video), per lane in R, G, B order.
GUARD_BAND = np.array([0b1011001100, 0b0100110011, 0b1011001100], np.int64)
CLOCK_WORD = 0b1111100000  # TMDS clock lane: one period per pixel, 5 bits high, 5 low (LSB first)
LANES = ("R", "G", "B", "clock")  # array order everywhere in this module (HDMI pairs: 2, 1, 0, C)


def _tmds_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TMDS 8b/10b as a finite state machine over the running disparity.

    Returns (states, word, nxt): `states` holds the reachable disparity values, and for state
    index s and byte d, word[s, d] is the 10-bit output and nxt[s, d] the next state index. With
    these, encoding a line is two table lookups per pixel instead of ~20 array ops.
    """
    qm = np.zeros(256, np.int64)
    for d in range(256):
        bits = [(d >> i) & 1 for i in range(8)]
        n1 = sum(bits)
        xnor = n1 > 4 or (n1 == 4 and bits[0] == 0)
        q = [bits[0]]
        for i in range(1, 8):
            q.append(1 - (q[-1] ^ bits[i]) if xnor else q[-1] ^ bits[i])
        q.append(0 if xnor else 1)
        qm[d] = sum(b << i for i, b in enumerate(q))

    def step(cnt: int, d: int) -> tuple[int, int]:
        q = int(qm[d])
        q8, low = (q >> 8) & 1, q & 0xFF
        a = bin(low).count("1")
        b = 8 - a
        inv = (~low) & 0xFF
        if cnt == 0 or a == b:
            word = ((1 - q8) << 9) | (q8 << 8) | (low if q8 else inv)
            return word, cnt + ((a - b) if q8 else (b - a))
        if (cnt > 0 and a > b) or (cnt < 0 and b > a):
            return (1 << 9) | (q8 << 8) | inv, cnt + 2 * q8 + (b - a)
        return (q8 << 8) | low, cnt - 2 * (1 - q8) + (a - b)

    states, todo, seen = [], [0], {0}
    while todo:
        c = todo.pop()
        states.append(c)
        for d in range(256):
            n = step(c, d)[1]
            if n not in seen:
                seen.add(n)
                todo.append(n)
    states = sorted(states)
    index = {c: i for i, c in enumerate(states)}
    word = np.zeros((len(states), 256), np.int16)
    nxt = np.zeros((len(states), 256), np.int16)
    for c in states:
        for d in range(256):
            w, n = step(c, d)
            word[index[c], d], nxt[index[c], d] = w, index[n]
    return np.array(states), word, nxt


_STATES, _WORD, _NEXT = _tmds_tables()
_S0 = int(np.flatnonzero(_STATES == 0)[0])


def tmds_encode(channel: np.ndarray) -> np.ndarray:
    """(..., W) uint8 -> (..., W) 10-bit TMDS words, one line per row.

    The disparity counter starts at 0 on every line: the encoder resets it during control
    periods, and every active line follows horizontal blanking. Any leading dims are lines.
    """
    ch = np.asarray(channel, np.uint8)
    shape = ch.shape
    ch = ch.reshape(-1, shape[-1])
    out = np.empty(ch.shape, np.int16)
    s = np.full(ch.shape[0], _S0, np.intp)
    for x in range(ch.shape[1]):
        d = ch[:, x]
        out[:, x] = _WORD[s, d]
        s = _NEXT[s, d]
    return out.reshape(shape).astype(np.int64)


@dataclass(frozen=True)
class Timing:
    """Blanking layout as fractions of the blanking interval (exact CEA values are not needed:
    only the token pattern matters to the emission). hdmi=True adds the 8 px video preamble and
    2 px guard band before each active line (DVI has neither)."""

    h_front: float = 0.25
    h_sync: float = 0.3
    v_front: float = 0.15
    v_sync: float = 0.15
    sync_active_high: bool = True
    hdmi: bool = True


def tmds_frame(img: np.ndarray, target: TargetConfig, timing: Timing | None = None) -> np.ndarray:
    """(H,W) or (H,W,3) uint8 RGB screen -> (3, v_total, h_total) TMDS words incl. blanking.

    timing=None keeps the flat blanking (control token 00 everywhere) of the first simulator;
    pass a Timing for real control periods (HSYNC/VSYNC on blue, HDMI preamble + guard band).
    """
    w, h = target.resolution
    rgb = img if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
    if rgb.shape[:2] != (h, w):
        raise ValueError(f"image is {rgb.shape[1]}x{rgb.shape[0]}, target is {w}x{h}")
    ht, vt = target.h_total, target.v_total
    words = np.full((3, vt, ht), CTRL_TOKEN, np.int64)
    words[:, :h, :w] = tmds_encode(np.moveaxis(rgb, 2, 0))
    if timing is None:
        return words
    hb, vb = ht - w, vt - h
    hs0 = w + int(hb * timing.h_front)
    hs1 = min(ht, hs0 + max(1, int(hb * timing.h_sync)))
    vs0 = h + int(vb * timing.v_front)
    vs1 = min(vt, vs0 + max(1, int(vb * timing.v_sync)))
    on = int(timing.sync_active_high)
    hsync = np.full(ht, 1 - on)
    hsync[hs0:hs1] = on
    vsync = np.full(vt, 1 - on)
    vsync[vs0:vs1] = on
    ctl = (vsync[:, None] << 1) | hsync[None, :]
    blank = np.ones((vt, ht), bool)
    blank[:h, :w] = False
    words[2][blank] = CTRL_TOKENS[ctl[blank]]
    if timing.hdmi and hb >= 12:  # preamble (CTL0 = 1 on green) then guard band, before active
        pre = slice(ht - 10, ht - 2)
        words[1, : h - 1, pre] = CTRL_TOKENS[1]
        words[:, : h - 1, ht - 2 :] = GUARD_BAND[:, None, None]
        if vt > h:  # the line before the first active line is the last blanking line
            words[1, vt - 1, pre] = CTRL_TOKENS[1]
            words[:, vt - 1, ht - 2 :] = GUARD_BAND[:, None]
    return words


@lru_cache(maxsize=64)
def _symbol_table(harmonic: int, differential: bool) -> np.ndarray:
    """(2, 1024) complex: projection of one 10-bit word onto harmonic `harmonic`, given the last
    bit of the previous word. One complex value per pixel replaces 10 bit samples."""
    bits = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(np.float64)  # LSB first
    s = bits * 2 - 1
    w = np.exp(-2j * np.pi * harmonic * np.arange(10) / 10)
    if not differential:
        t = s @ w
        return np.stack([t, t])
    out = np.empty((2, 1024), np.complex128)
    for prev in (0, 1):
        e = np.diff(s, axis=1, prepend=np.full((1024, 1), 2.0 * prev - 1))
        out[prev] = e @ w
    return out


@lru_cache(maxsize=64)
def _symbol_table_c64(harmonic: int, differential: bool) -> np.ndarray:
    return _symbol_table(harmonic, differential).astype(np.complex64)


def lane_baseband(words: np.ndarray, harmonic: int, differential: bool = True) -> np.ndarray:
    """(L,V,H) TMDS words -> (L, V*H) complex64 baseband per lane at harmonic * pixel clock.

    The stream is periodic (one frame of a static screen), so the first word's previous bit is
    the frame's last bit.
    """
    flat = words.reshape(words.shape[0], -1)
    prev = (np.roll(flat, 1, axis=1) >> 9) & 1
    return _symbol_table_c64(harmonic, differential)[prev, flat]


def harmonic_baseband(words: np.ndarray, harmonic: int, differential: bool = True) -> np.ndarray:
    """(3,V,H) TMDS words -> (V*H,) complex baseband at the pixel rate for that harmonic, lanes
    summed with equal weight and no skew (the Deep-TEMPEST simulator's assumption)."""
    return lane_baseband(words, harmonic, differential).sum(axis=0)


def clock_symbol(harmonic: int, differential: bool = True) -> complex:
    """The clock lane's constant per-pixel value at a harmonic (0 for even harmonics)."""
    return complex(_symbol_table(harmonic, differential)[CLOCK_WORD >> 9 & 1, CLOCK_WORD])


@dataclass
class LaneModel:
    """How strongly each TMDS pair (R, G, B, clock) reaches the antenna, per harmonic.

    weight(k) = gain * coupling[k] * exp(-j 2 pi k skew / 10) * exp(-2 (pi k edge / 10)^2):
    complex gain per pair, inter-pair skew in bit periods (HDMI allows ~0.15 px), a Gaussian
    edge of rms `edge` bits (rise time), and a per-harmonic coupling term for cable resonances
    and placement. `equal()` is the Deep-TEMPEST assumption; `random()` is cable randomisation.
    """

    gain: np.ndarray = field(default_factory=lambda: np.ones(4, np.complex128))
    skew_bits: np.ndarray = field(default_factory=lambda: np.zeros(4))
    edge_bits: np.ndarray = field(default_factory=lambda: np.zeros(4))
    coupling: dict = field(default_factory=dict)  # harmonic -> (4,) complex

    @classmethod
    def equal(cls, clock: bool = False) -> LaneModel:
        g = np.ones(4, np.complex128)
        g[3] = 1.0 if clock else 0.0
        return cls(gain=g)

    @classmethod
    def random(cls, rng: np.random.Generator, harmonics: tuple[int, ...] = (),
               gain_spread_db: float = 3.0, max_skew_bits: float = 1.5, edge_bits: float = 0.15,
               coupling_spread_db: float = 2.0, clock_level: tuple[float, float] = (0.2, 1.0)
               ) -> LaneModel:
        db = rng.uniform(-gain_spread_db, gain_spread_db, 4)
        gain = 10 ** (db / 20) * np.exp(1j * rng.uniform(-np.pi, np.pi, 4))
        gain[3] *= rng.uniform(*clock_level)
        skew = rng.uniform(-max_skew_bits / 2, max_skew_bits / 2, 4)
        edge = edge_bits * rng.uniform(0.7, 1.3, 4)
        coup = {k: 10 ** (rng.uniform(-coupling_spread_db, coupling_spread_db, 4) / 20)
                * np.exp(1j * rng.uniform(-0.5, 0.5, 4)) for k in harmonics}
        return cls(gain=gain, skew_bits=skew, edge_bits=edge, coupling=coup)

    def weights(self, harmonic: int) -> np.ndarray:
        k = harmonic
        c = self.coupling.get(k, np.ones(4))
        return (self.gain * c * np.exp(-2j * np.pi * k * self.skew_bits / 10)
                * np.exp(-2 * (np.pi * k * self.edge_bits / 10) ** 2))


def emanation(words: np.ndarray, harmonics: tuple[int, ...] | list[int],
              lanes: LaneModel | None = None, differential: bool = True) -> np.ndarray:
    """(3,V,H) TMDS words -> (K, V*H) complex64 baseband, one row per harmonic, with per-lane
    complex weights and the clock pair. lanes=None is the equal-weight 3-lane sum."""
    lanes = lanes or LaneModel.equal()
    out = np.empty((len(harmonics), words[0].size), np.complex64)
    for i, k in enumerate(harmonics):
        wk = lanes.weights(k).astype(np.complex64)
        out[i] = wk[:3] @ lane_baseband(words, k, differential)
        out[i] += wk[3] * np.complex64(clock_symbol(k, differential))
    return out


@dataclass
class EmanationParams:
    harmonic: int = 3
    sample_rate_sps: float = 50e6
    snr_db: float = 10.0
    freq_offset_hz: float = 7.0
    phase_rad: float = 0.4
    clock_ppm: float = 0.0  # monitor pixel clock vs nominal (exercises frame sync)
    differential: bool = True
    seed: int = 0
    phase_noise_rad_per_sqrt_s: float = 0.0  # oscillator random walk (crystal drift)
    adc_bits: int | None = None  # e.g. 8 for HackRF; None = float samples
    adc_backoff: float = 0.25  # rms as a fraction of ADC full scale
    meta: dict = field(default_factory=dict)


def to_iq(z: np.ndarray, target: TargetConfig, n_frames: int, p: EmanationParams) -> np.ndarray:
    """One frame of pixel-rate baseband -> complex64 IQ of `n_frames` frames at the SDR rate:
    band-limited resampling, carrier offset/phase (+ drift), complex AWGN, optional ADC."""
    from scipy.signal import resample_poly

    rng = np.random.default_rng(p.seed)
    pclk = target.pixel_clock * (1 + p.clock_ppm * 1e-6)
    ratio = Fraction(p.sample_rate_sps / pclk).limit_denominator(2000)
    iq = resample_poly(np.tile(z.astype(np.complex64), n_frames), ratio.numerator,
                       ratio.denominator).astype(np.complex64)
    t = np.arange(len(iq), dtype=np.float64) / p.sample_rate_sps
    ph = 2 * np.pi * p.freq_offset_hz * t + p.phase_rad
    if p.phase_noise_rad_per_sqrt_s:
        ph += np.cumsum(rng.standard_normal(len(iq))) * (
            p.phase_noise_rad_per_sqrt_s / np.sqrt(p.sample_rate_sps))
    iq *= np.exp(1j * ph).astype(np.complex64)
    sig_p = float(np.mean(np.abs(iq) ** 2))
    sigma = np.float32(np.sqrt(sig_p / 10 ** (p.snr_db / 10) / 2))
    iq += sigma * (rng.standard_normal(len(iq), np.float32)
                   + 1j * rng.standard_normal(len(iq), np.float32))
    if p.adc_bits:
        fs = 2 ** (p.adc_bits - 1)
        scale = (fs - 1) * p.adc_backoff / np.sqrt(np.mean(np.abs(iq) ** 2) / 2)
        q = lambda v: np.clip(np.round(v * scale), -fs, fs - 1)  # noqa: E731
        iq = ((q(iq.real) + 1j * q(iq.imag)) / fs).astype(np.complex64)
    return iq


def simulate_capture(img: np.ndarray, target: TargetConfig, n_frames: int,
                     p: EmanationParams, lanes: LaneModel | None = None,
                     timing: Timing | None = None) -> np.ndarray:
    """Static screen -> complex64 IQ of `n_frames` frames as an SDR would record it.
    Defaults (lanes=None, timing=None) keep the equal-weight 3-lane model."""
    z = emanation(tmds_frame(img, target, timing), (p.harmonic,), lanes, p.differential)[0]
    return to_iq(z, target, n_frames, p)


def simulate_harmonics(img: np.ndarray, target: TargetConfig, n_frames: int,
                       p: EmanationParams, harmonics: tuple[int, ...],
                       lanes: LaneModel | None = None, timing: Timing | None = Timing()
                       ) -> list[np.ndarray]:
    """Sequential captures of one static screen at several harmonics (retune between them):
    same screen and cable, independent noise, carrier phase and offset per capture."""
    words = tmds_frame(img, target, timing)
    z = emanation(words, harmonics, lanes, p.differential)
    rng = np.random.default_rng(p.seed)
    out = []
    for i, k in enumerate(harmonics):
        pk = replace(p, harmonic=k, seed=p.seed + 1000 * (i + 1),
                     phase_rad=float(rng.uniform(-np.pi, np.pi)),
                     freq_offset_hz=p.freq_offset_hz * float(rng.uniform(0.5, 1.5)))
        out.append(to_iq(z[i], target, n_frames, pk))
    return out


def text_screen(target: TargetConfig, seed: int = 0, dark: bool = False) -> np.ndarray:
    """A test screen: headline, medium and body text tiers (uint8 grayscale)."""
    from PIL import Image, ImageDraw, ImageFont

    w, h = target.resolution
    bg, fg = (30, 220) if dark else (255, 0)
    im = Image.new("L", (w, h), bg)
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(seed)
    words = ("signal raster stack restore phosphor capture harmonic pixel clock frame line "
             "blanking carrier sample noise filter model screen cable shield emission").split()
    y = int(h * 0.04)
    for size, n_lines in ((h // 12, 1), (h // 22, 3), (h // 40, 8)):
        font = ImageFont.load_default(size=size)
        for _ in range(n_lines):
            text = " ".join(rng.choice(words, 12)).capitalize()
            d.text((int(w * 0.04), y), text, fill=fg, font=font)
            y += int(size * 1.35)
        y += size // 2
    return np.asarray(im, np.uint8)


def write_capture(out: Path, img: np.ndarray, iq: np.ndarray, meta: dict) -> None:
    from PIL import Image

    from rephos.io_utils import write_iq, write_json

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_iq(out, iq)
    Image.fromarray(img).save(out.with_suffix(".gt.png"))
    write_json(out.with_suffix(".json"), meta)
