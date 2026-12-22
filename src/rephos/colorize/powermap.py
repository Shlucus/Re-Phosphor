"""Colour map from leak power: for receivers without a phase reference (RTL-SDR folding |IQ|^2).

At harmonic k a uniform region of colour c leaks the mean power

    P_k(c) = |B_k(c) . w_k|^2 + N_k

with B_k the TMDS lane basis (`forward.lane_basis`), w_k four complex lane weights (R, G, B pairs +
clock, set by cable and antenna) and N_k the receiver noise floor. On real HDMI this model explains
97-99 % of the measured variance once w_k and N_k are fitted from a test card.

Power at one harmonic is a near-random function of the exact bytes (one level up can double or
halve it), so a colour can't be read off a single harmonic. Two harmonics from different k mod 10
classes give two independent numbers per region. That is not enough to invert to an arbitrary
RGB, but it is enough to pick the right entry from a short candidate list, such as the colours of
an app theme, and to tell those accents from the theme's neutrals.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import as_strided
from scipy.ndimage import uniform_filter1d

from rephos.colorize.forward import lane_basis
from rephos.colorize.palette import srgb_to_lab

try:  # optional, see setup.py
    from rephos.colorize._merge import merge_tiles
except ImportError:
    merge_tiles = None


def _fit_lanes(B: np.ndarray, P: np.ndarray, restarts: int, iters: int, seed: int
               ) -> tuple[np.ndarray, float, float]:
    """Levenberg-Marquardt for P ~ |B w|^2 + N over (re w, im w, N). B (n, L) complex."""
    rng = np.random.default_rng(seed)
    L = B.shape[1]
    scale = np.sqrt(max(float(P.mean()), 1e-12)) / (np.abs(B).mean() * L + 1e-12)
    Br, Bi = B.real, B.imag

    def resid(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = B @ (t[:L] + 1j * t[L:2 * L])
        r = z.real ** 2 + z.imag ** 2 + t[-1] - P
        J = np.empty((len(P), 2 * L + 1))
        J[:, :L] = 2 * (z.real[:, None] * Br + z.imag[:, None] * Bi)      # d/d re w
        J[:, L:2 * L] = 2 * (z.imag[:, None] * Br - z.real[:, None] * Bi)  # d/d im w
        J[:, -1] = 1.0
        return r, J

    best: tuple[float, np.ndarray] | None = None
    for _ in range(restarts):
        t = np.r_[rng.normal(size=2 * L) * scale, float(P.min()) * rng.uniform(0, 0.9)]
        lam = 1e-3
        r, J = resid(t)
        cost = float(r @ r)
        for _ in range(iters):
            A = J.T @ J
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -(J.T @ r))
            r2, J2 = resid(t + step)
            c2 = float(r2 @ r2)
            if c2 < cost:
                done = cost - c2 < 1e-10 * cost
                t, r, J, cost, lam = t + step, r2, J2, c2, max(lam * 0.3, 1e-12)
                if done:
                    break
            else:
                lam *= 10
                if lam > 1e10:
                    break
        if best is None or cost < best[0]:
            best = (cost, t)
    cost, t = best
    w = t[:L] + 1j * t[L:2 * L]
    w = w * np.exp(-1j * np.angle(w[1 if L > 1 else 0]))  # global phase is unobservable
    return w, float(t[-1]), cost


@dataclass
class PowerCalibration:
    """Per-harmonic lane weights, noise floor and residual noise, fitted from a test card."""

    harmonics: tuple[int, ...]
    weights: np.ndarray  # (K, 4) complex
    floor: np.ndarray  # (K,)
    sigma: np.ndarray  # (K,) robust residual std of one calibration patch
    r2: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (K,) variance explained

    @classmethod
    def fit(cls, power: np.ndarray, rgb: np.ndarray, harmonics: tuple[int, ...],
            restarts: int = 6, iters: int = 200, seed: int = 0) -> PowerCalibration:
        """power: (n, K) mean patch power per harmonic; rgb: (n, 3) the patches' colours."""
        power = np.asarray(power, np.float64).reshape(len(rgb), len(harmonics))
        B = lane_basis(rgb, tuple(harmonics))
        K = len(harmonics)
        w, n, s, r2 = np.empty((K, 4), np.complex128), np.empty(K), np.empty(K), np.empty(K)
        for i in range(K):
            w[i], n[i], _ = _fit_lanes(B[:, i], power[:, i], restarts, iters, seed + i)
            r = power[:, i] - (np.abs(B[:, i] @ w[i]) ** 2 + n[i])
            s[i] = 1.4826 * np.median(np.abs(r - np.median(r)))
            r2[i] = 1.0 - float(np.mean(r ** 2)) / max(float(power[:, i].var()), 1e-12)
        return cls(tuple(harmonics), w, n, s, r2)

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        """(n, 3) colours -> (n, K) expected power."""
        B = lane_basis(rgb, self.harmonics)
        return np.abs(np.einsum("nkl,kl->nk", B, self.weights)) ** 2 + self.floor

    def select(self, harmonics: tuple[int, ...]) -> PowerCalibration:
        i = [self.harmonics.index(k) for k in harmonics]
        return PowerCalibration(tuple(harmonics), self.weights[i], self.floor[i], self.sigma[i],
                                self.r2[i] if len(self.r2) else self.r2)

    def to_dict(self) -> dict:
        return {"harmonics": list(self.harmonics),
                "weights": [[[float(z.real), float(z.imag)] for z in row] for row in self.weights],
                "floor": self.floor.tolist(), "sigma": self.sigma.tolist(), "r2": self.r2.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> PowerCalibration:
        w = np.array(d["weights"], np.float64)
        return cls(tuple(d["harmonics"]), w[..., 0] + 1j * w[..., 1], np.array(d["floor"]),
                   np.array(d["sigma"]), np.array(d.get("r2", [])))


def is_neutral(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    return rgb.max(-1) == rgb.min(-1)


@dataclass
class ThemeDecoder:
    """Pick, per region, the theme colour that best explains its power at every harmonic.

    `neutral_bias` (in chi-square units) makes a colour answer pay extra over a neutral one; tune
    it on calibration data with `tune_bias` to hold the neutral false-positive rate.
    """

    cal: PowerCalibration
    theme: np.ndarray  # (M, 3) uint8
    neutral_bias: float = 0.0

    def __post_init__(self) -> None:
        self.theme = np.unique(np.asarray(self.theme, np.uint8).reshape(-1, 3), axis=0)
        self.mu = self.cal.predict(self.theme)  # (M, K)
        self.neutral = is_neutral(self.theme)

    def cost(self, power: np.ndarray, noise_scale: float | np.ndarray = 1.0) -> np.ndarray:
        """(T, K) region power -> (T, M) chi-square per theme colour (+ bias on colours)."""
        p = np.asarray(power, np.float64).reshape(-1, len(self.cal.harmonics))
        s = self.cal.sigma * np.reshape(noise_scale, (-1, 1))
        d = np.zeros((len(p), len(self.theme)))
        for k in range(p.shape[1]):  # loop over the few harmonics, not over regions
            d += ((p[:, k, None] - self.mu[None, :, k]) / s[:, k, None]) ** 2
        return d + self.neutral_bias * (~self.neutral)[None]

    def __call__(self, power: np.ndarray, noise_scale: float | np.ndarray = 1.0
                 ) -> tuple[np.ndarray, np.ndarray]:
        """-> (theme index (T,), RGB (T, 3))."""
        i = self.cost(power, noise_scale).argmin(1)
        return i, self.theme[i]

    def tune_bias(self, power: np.ndarray, rgb: np.ndarray, max_fpr: float = 0.05,
                  grid: tuple[float, ...] = (0, 1, 2, 4, 6, 9, 12, 16, 25, 36, 50)) -> float:
        """Smallest bias whose neutral false-positive rate on labelled regions is <= max_fpr."""
        neutral = is_neutral(rgb)
        bias = self.neutral_bias
        for b in grid:
            self.neutral_bias = float(b)
            if not neutral.any():
                break
            _, pred = self(power)
            if np.mean(~is_neutral(pred[neutral])) <= max_fpr:
                break
        else:
            b = grid[-1]
        self.neutral_bias = float(b) if neutral.any() else bias
        return self.neutral_bias


def grey_distance(cal: PowerCalibration, power: np.ndarray, noise_scale: float = 1.0
                  ) -> np.ndarray:
    """Leak-only colour cue: distance (in noise sigmas) from the nearest of the 256 greys.

    No theme needed, but a colour whose words collide with some grey's is missed, and on real
    captures that is about half of arbitrary colours with two harmonics."""
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    return np.sqrt(ThemeDecoder(cal, greys).cost(power, noise_scale).min(1))


def box_mean(img: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Same-size box mean (edge-clamped) via cumulative sums: O(pixels) for any box size."""
    a = np.pad(np.asarray(img, np.float64), ((rows // 2, rows - 1 - rows // 2),
                                            (cols // 2, cols - 1 - cols // 2)), mode="edge")
    c = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    h, w = img.shape
    return (c[rows:rows + h, cols:cols + w] - c[:h, cols:cols + w] - c[rows:rows + h, :w]
            + c[:h, :w]) / (rows * cols)


def theme_map(rasters: np.ndarray, decoder: ThemeDecoder, box: tuple[int, int] = (12, 3),
              noise_scale: float = 1.0, smooth: float = 2.0, iters: int = 5,
              aggregate: str = "power") -> np.ndarray:
    """(K, H, W) folded power rasters (active area, one per harmonic, same grid) -> (H, W) index
    into decoder.theme.

    UI regions are large, so evidence is pooled over a box around each bin. `noise_scale` is the
    noise of one bin relative to one calibration patch. aggregate="cost" scores every bin on its
    own and averages the chi-square over the box, so a box that straddles text and background
    votes for the majority colour; "power" averages the power first (less noise, but a mixed box
    looks like a third colour). Then a few iterated-conditional-modes passes of a Potts prior
    (`smooth` chi-square per disagreeing 8-neighbour) clean up isolated errors."""
    K, h, w = rasters.shape
    n = box[0] * box[1]
    if aggregate == "power":
        p = np.stack([box_mean(r, *box) for r in rasters], -1).reshape(-1, K)
        cost = decoder.cost(p, noise_scale / np.sqrt(n)).reshape(h, w, -1)
    else:
        c = decoder.cost(np.stack(list(rasters), -1).reshape(-1, K), noise_scale)
        cost = np.stack([box_mean(c[:, m].reshape(h, w), *box) for m in range(c.shape[1])], -1)
        cost *= n  # sum, not mean: keep chi-square units for the bias and the Potts weight
    lab = cost.argmin(-1)
    if smooth <= 0:
        return lab
    M = cost.shape[-1]
    for _ in range(iters):
        onehot = (lab[..., None] == np.arange(M)).astype(np.float64)
        same = np.stack([box_mean(onehot[..., m], 3, 3) * 9 - onehot[..., m] for m in range(M)], -1)
        new = (cost + smooth * (8 - same)).argmin(-1)
        if np.array_equal(new, lab):
            break
        lab = new
    return lab


@dataclass
class Region:
    rows: tuple[int, int]  # raster rows [y0, y1)
    bins: tuple[int, int]  # raster bins [b0, b1)
    colour: int  # index into RegionMap.theme
    confidence: float  # 0..1, from the pooled chi-square margin over the best neutral


@dataclass
class RegionMap:
    """Conservative colour guide for the restore model: the frame defaults to the theme's
    background neutral, and only box-shaped regions with strong pooled evidence get an accent."""

    theme: np.ndarray  # (M, 3)
    background: int  # theme index
    dark: bool  # dark-mode page
    labels: np.ndarray  # (H, W) theme index per raster bin
    confidence: np.ndarray  # (H, W) 0 where neutral
    regions: list[Region]
    layout: np.ndarray  # (H, W) labels, with every other area as its most likely theme neutral
    panels: list[tuple[int, int, int, int]] = field(default_factory=list)  # `layout_tree` boxes

    def rgb(self) -> np.ndarray:
        """Accents on a flat background."""
        return self.theme[self.labels]

    def layout_rgb(self) -> np.ndarray:
        """Accents plus the page structure (panels, cards, text) in theme greys."""
        return self.theme[self.layout]


def blanking_mask(v_total: int, bins: int, height: int, width_bins: int, guard: int = 1
                  ) -> np.ndarray:
    """(v_total, bins) True where a raster with its active area at the origin is pure blanking.
    `guard` rows/bins next to the active area are left out (receiver filter smear)."""
    m = np.zeros((v_total, bins), bool)
    m[height + guard:] = True
    m[:, width_bins + guard:bins - guard] = True
    return m


def blanking_lock(raster: np.ndarray, template: np.ndarray, mask: np.ndarray
                  ) -> tuple[tuple[int, int], float]:
    """Origin (row, bin) of the active area and the level drift of this capture.

    Blanking carries the same bytes on every screen, so its folded pattern from a calibration
    capture finds the origin whatever the picture shows. The mean over it is also a free power
    reference: receiver gain and interference move from capture to capture, and that shift
    (returned as the drift, to be subtracted from the raster) would otherwise turn greys into
    accents. `template` is a raster of the same link and harmonic, origin at (0, 0)."""
    fa, n = np.fft.rfft2, int(mask.sum())
    fm = np.conj(fa(mask.astype(np.float64)))
    ref = float(template[mask].mean())
    ft = np.conj(fa(np.where(mask, template - ref, 0.0)))
    fr = fa(raster)
    s1 = np.fft.irfft2(fr * fm, raster.shape)
    s2 = np.fft.irfft2(fa(raster * raster) * fm, raster.shape)
    st = np.fft.irfft2(fr * ft, raster.shape)
    i, j = np.unravel_index(int(np.argmin(s2 - s1 * s1 / n - 2 * st)), raster.shape)
    return (int(i), int(j)), float(s1[i, j] / n - ref)


def segment_boxes(rasters: np.ndarray, noise: np.ndarray, merge: float = 80.0, tile: int = 4
                  ) -> np.ndarray:
    """(K, H, W) power -> (H, W) region ids: find the flat areas before asking for their colour.

    Greedy (Ward) merging of neighbouring tiles of `tile` rows x 1 bin on log power, where
    `noise` is the relative noise of one bin per harmonic. Two areas stay apart when their
    difference is worth more than `merge` in chi-square units, using every harmonic at once, so
    edges seen in any harmonic count."""
    k_, h, w = rasters.shape
    rows = h // tile
    x = np.log(np.maximum(rasters[:, :rows * tile], 1e-9)) / np.asarray(noise)[:, None, None]
    x = x.reshape(k_, rows, tile, w).mean(2).reshape(k_, -1)
    if merge_tiles is not None:
        root = np.empty(rows * w, np.intc)
        merge_tiles(np.ascontiguousarray(x.T), k_, rows, w, tile, merge, root)
    else:
        root = _merge_tiles(x, rows, w, tile, merge)
    lab = np.unique(root, return_inverse=True)[1].reshape(rows, w)
    lab = np.repeat(lab, tile, 0)
    return np.concatenate([lab, np.repeat(lab[-1:], h - len(lab), 0)]) if len(lab) < h else lab


def _merge_tiles(x: np.ndarray, rows: int, w: int, tile: int, merge: float) -> np.ndarray:
    """(K, rows * w) tile means -> the tile each tile is merged into, cheapest merge first."""
    count = rows * w
    ids = np.arange(count).reshape(rows, w)
    pairs = np.concatenate([np.stack([ids[:, :-1].ravel(), ids[:, 1:].ravel()], 1),
                            np.stack([ids[:-1].ravel(), ids[1:].ravel()], 1)])
    first = tile / 2 * ((x[:, pairs[:, 0]] - x[:, pairs[:, 1]]) ** 2).sum(0)
    ok = first <= merge
    near: list[set[int]] = [set() for _ in range(count)]
    for a, b in pairs.tolist():
        near[a].add(b)
        near[b].add(a)
    zero = [0] * int(ok.sum())
    heap = list(zip(first[ok].tolist(), *pairs[ok].T.tolist(), zero, zero, strict=True))
    heapq.heapify(heap)
    # flat lists, first two harmonics unrolled: this loop runs once per merge and neighbour
    mean = x.tolist()
    m0, m1, more = mean[0], mean[1] if len(x) > 1 else [0.0] * count, mean[2:]
    size, parent, version = [float(tile)] * count, list(range(count)), [0] * count
    while heap:
        _, a, b, va, vb = heapq.heappop(heap)
        if version[a] != va or version[b] != vb or parent[a] != a or parent[b] != b:
            continue
        if len(near[a]) < len(near[b]):
            a, b = b, a
        na, nb = size[a], size[b]
        n = size[a] = na + nb
        p0 = m0[a] = (m0[a] * na + m0[b] * nb) / n
        p1 = m1[a] = (m1[a] * na + m1[b] * nb) / n
        for m in more:
            m[a] = (m[a] * na + m[b] * nb) / n
        parent[b] = a
        now = version[a] = version[a] + 1
        mine, other = near[a], near[b]
        mine.discard(b)
        other.discard(a)
        for c in other:
            near[c].discard(b)
            near[c].add(a)
        mine |= other
        near[b] = set()
        for c in mine:
            d0, d1 = p0 - m0[c], p1 - m1[c]
            d = d0 * d0 + d1 * d1
            for m in more:
                d += (m[a] - m[c]) ** 2
            d *= n * size[c] / (n + size[c])
            if d <= merge:
                heapq.heappush(heap, (d, a, c, now, version[c]))
    root = np.array(parent)
    while not np.array_equal(root, root[root]):
        root = root[root]
    return root


def level_by_blanking(rasters: np.ndarray, template: np.ndarray, height: int, width: int,
                      smooth: int = 15, noise_factor: float = 1.5
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(K, v_total, bins) rasters with the frame corner at (0, 0) -> active area, base, noise.

    The blanking beside every row should read the same as in the calibration `template`. Where it
    does not, interference or the receiver moved the level, so each row is put back by what its
    own blanking shows (averaged over `smooth` rows). `base` is the blanking level per harmonic
    and `noise` the relative noise of one bin, measured in the blanking of this very capture
    (`noise_factor` allows for the picture area being a little rougher)."""
    side = np.s_[:, :height, width + 2:rasters.shape[2] - 2]
    x, ref = rasters[side], template[side]
    base = ref.mean((1, 2))
    off = uniform_filter1d(x.mean(2) - base[:, None], smooth, axis=1, mode="nearest")
    active = rasters[:, :height, :width] - off[:, :, None]
    x = x - off[:, :, None]
    step = np.abs(x[:, 4:] - x[:, :-4])  # rows this close carry the same blanking
    noise = 1.4826 * np.median(step, axis=(1, 2)) / np.sqrt(2) / active.mean((1, 2))
    return active, base, np.maximum(noise * noise_factor, 1e-3)


def fit_gain(rasters: np.ndarray, labels: np.ndarray, cal: PowerCalibration, theme: np.ndarray,
             base: np.ndarray, start: np.ndarray | None = None, low: float = 0.7,
             high: float = 1.6, width: float = 0.2, model_error: float = 0.02,
             cap: float = 16.0, min_area: int = 40) -> np.ndarray:
    """(K,) receiver gain since calibration, from the page itself.

    Every flat area of `labels` (from `segment_boxes`) has to be some theme colour, so the right
    gains are the ones that land all areas on the theme at once. Text and mixed areas match
    nothing: `cap` limits what one of them can cost. `base` is the blanking level the gain turns
    around; divide it out with base + (rasters - base) / gain. A `start` from the last frame
    saves the wide search."""
    lab = labels.ravel()
    n = np.bincount(lab)
    keep = n >= min_area
    k_ = len(rasters)
    if not keep.any():
        return np.ones(k_)
    mean = np.stack([np.bincount(lab, x.ravel()) / np.maximum(n, 1) for x in rasters], 1)[keep]
    w = np.sqrt(n[keep].astype(np.float64))
    mu = cal.predict(np.asarray(theme, np.uint8))
    s2 = cal.sigma ** 2 + (model_error * mu) ** 2
    grid = np.exp(np.linspace(np.log(low), np.log(high), 41))
    prior = 0.1 * w.sum() * (np.log(grid) / width) ** 2
    # (K, gain, area, colour): what each harmonic adds to the misfit
    part = np.stack([(mean[:, i, None] - base[i] - grid[:, None, None] * (mu[:, i] - base[i])) ** 2
                     / s2[:, i] for i in range(k_)])
    if start is None:
        first = [grid.searchsorted(g) for g in (0.85, 1.0, 1.25)]
        starts = [list(g) + [first[1]] * (k_ - min(k_, 2))
                  for g in itertools.product(first, repeat=min(k_, 2))]
    else:
        starts = [[int(np.abs(grid - g).argmin()) for g in start]]
    best = (np.inf, starts[0])
    for at in starts:
        cost = np.inf
        for _ in range(8):
            for i in range(k_):
                rest = sum(part[j, at[j]] for j in range(k_) if j != i)
                c = (w * np.minimum((part[i] + rest).min(2), cap)).sum(1) + prior
                at[i] = int(c.argmin())
            total = float(c.min() + sum(prior[at[j]] for j in range(k_ - 1)))
            if total >= cost:
                break
            cost = total
        if cost < best[0]:
            best = (cost, at)
    return grid[best[1]]


@dataclass
class Layout:
    """Page structure from `layout_tree`, no colour claimed."""

    labels: np.ndarray  # (H, W) panel id per raster bin, panels merged when they look alike
    panels: list[tuple[int, int, int, int]]  # nested boxes: rows [y0, y1), bins [b0, b1)


def layout_tree(rasters: np.ndarray, noise: np.ndarray, price: float = 40.0, tile: int = 12,
                merge: float = 160.0, min_panel: float = 0.015, max_bins: int = 64) -> Layout:
    """(K, H, W) power -> title bars, sidebars, cards: the best way to saw the page into boxes.

    App windows are cut edge to edge: bars first, then the sidebar, then cards. Among all such
    nested straight cuts this finds the one with the least squared error (log power, in noise
    units, all harmonics together) plus `price` per box. A cut is judged over its whole length,
    so an edge too faint to see in any one row still counts, where `segment_boxes` works outwards
    from small tiles and loses it. Exact, by dynamic programming over every box of `tile` rows x
    1 bin; about 0.1 s for 600 x 50. The work grows with the cube of the width, so bins are
    averaged in groups when there are more than `max_bins`. `panels` lists every box on the way
    down that covers at least `min_panel` of the frame. Boxes sit on the tile grid: use
    `segment_boxes` for colour."""
    k_, h0, w0 = rasters.shape
    rows = h0 // tile
    x = np.log(np.maximum(rasters[:, :rows * tile], 1e-9)) / np.asarray(noise)[:, None, None]
    x = x.reshape(k_, rows, tile, w0).mean(2)
    group = -(-w0 // max_bins)
    edge = np.append(np.arange(0, w0, group), w0)  # bin where each column of tiles starts
    if group > 1:
        x = np.add.reduceat(x, edge[:-1], 2) / np.diff(edge)
    x = x * np.sqrt(tile * group)
    x = x - x.mean((1, 2), keepdims=True)
    w = x.shape[2]
    lab, boxes = _best_cuts(x, price)
    panels = [(a * tile, h0 if b == rows else b * tile, int(edge[c]), int(edge[d]))
              for a, b, c, d in boxes if (b - a) * (d - c) >= min_panel * rows * w]
    lab = np.repeat(np.repeat(_merge_alike(lab, x, merge), tile, 0), np.diff(edge), 1)
    if len(lab) < h0:
        lab = np.concatenate([lab, np.repeat(lab[-1:], h0 - len(lab), 0)])
    return Layout(lab, panels)


def _best_cuts(x: np.ndarray, price: float, block: int = 64
               ) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """(K, rows, W) -> leaf id per tile and every box (a, b, c, d) = rows [a, b), columns [c, d)
    of the cheapest cut tree.

    Only the cost of the best tree of each box is kept. The cut itself is worked out again for the
    few boxes that end up in the tree. Column spans are numbered by width, then start, and stored
    `block` at a time so that a sum over all row cuts stays inside the processor's cache."""
    k_, rows, w = x.shape
    acc = np.zeros((k_ + 1, rows + 1, w + 1))
    acc[:k_, 1:, 1:] = x.cumsum(1).cumsum(2)
    acc[k_, 1:, 1:] = (x ** 2).sum(0).cumsum(0).cumsum(1)
    left = np.concatenate([np.arange(w - n + 1) for n in range(1, w + 1)])
    width = np.repeat(np.arange(1, w + 1), np.arange(w, 0, -1))
    span = np.r_[0, 0, np.cumsum(np.arange(w, 0, -1))]  # span[n]: number of the first of width n
    acc_l, acc_r = acc[:, :, left], acc[:, :, left + width]
    best = [np.empty((rows + 1, rows, min(block, len(left) - g)), np.float32)  # [height, row, span]
            for g in range(0, len(left), block)]
    work = np.empty(rows * max(rows * block, w * w), np.float32)
    for h in range(1, rows + 1):
        n = rows - h + 1  # boxes of this height, one per first row
        box = acc_r[:, h:] - acc_r[:, :n] - acc_l[:, h:] + acc_l[:, :n]
        cost = (box[k_] - (box[:k_] ** 2).sum(0) / (h * width) + price).astype(np.float32)
        if h > 1:  # upper part [i, row] plus lower part [h - i, row + i]
            for g, b in enumerate(best):
                m = b.shape[2]
                s0, s1, s2 = b.strides
                lower = as_strided(b[h - 1, 1:], (h - 1, n, m), (s1 - s0, s1, s2), writeable=False)
                both = np.add(b[1:h, :n], lower, out=work[:(h - 1) * n * m].reshape(h - 1, n, m))
                c = cost[:, g * block:g * block + m]
                np.minimum(c, both.min(0), out=c)
        flip = np.empty((w + 1, w, n), np.float32)  # [width, start, row]
        for j in range(1, w + 1):
            flip[j, :w - j + 1] = cost[:, span[j]:span[j + 1]].T
        s0, s1, s2 = flip.strides
        for j in range(2, w + 1):  # left part [i, start] plus right part [j - i, start + i]
            m = w - j + 1
            right = as_strided(flip[j - 1, 1:], (j - 1, m, n), (s1 - s0, s1, s2), writeable=False)
            both = np.add(flip[1:j, :m], right, out=work[:(j - 1) * m * n].reshape(j - 1, m, n))
            np.minimum(flip[j, :m], both.min(0), out=flip[j, :m])
            cost[:, span[j]:span[j + 1]] = flip[j, :m].T
        for g, b in enumerate(best):
            b[h, :n] = cost[:, g * block:(g + 1) * block]

    def cut(a: int, b: int, c: int, d: int) -> int:
        """> 0 rows above the cut, < 0 columns left of it, 0 for none."""
        h, n = b - a, d - c
        box = acc[:, b, d] - acc[:, a, d] - acc[:, b, c] + acc[:, a, c]
        low, at = np.float32(box[k_] - (box[:k_] ** 2).sum() / (h * n) + price), 0
        if h > 1:
            i, (g, j) = np.arange(1, h), divmod(int(span[n]) + c, block)
            v = best[g][i, a, j] + best[g][h - i, a + i, j]
            if v.min() < low:
                low, at = v.min(), int(v.argmin()) + 1
        if n > 1:
            i, row = np.arange(1, n), np.concatenate([q[h, a] for q in best])
            v = row[span[i] + c] + row[span[n - i] + c + i]
            if v.min() < low:
                at = -int(v.argmin()) - 1
        return at

    lab, boxes = np.zeros((rows, w), int), []
    todo, leaves = [(0, rows, 0, w)], 0
    while todo:
        a, b, c, d = todo.pop()
        boxes.append((a, b, c, d))
        z = cut(a, b, c, d)
        if z == 0:
            lab[a:b, c:d] = leaves
            leaves += 1
        elif z > 0:
            todo += [(a, a + z, c, d), (a + z, b, c, d)]
        else:
            todo += [(a, b, c, c - z), (a, b, c - z, d)]
    return lab, boxes


def _merge_alike(lab: np.ndarray, x: np.ndarray, limit: float) -> np.ndarray:
    """Join touching regions of `lab` whose means over x (K, rows, W) differ by < limit, most alike
    first. Every region remembers its best partner, so a merge only looks at its neighbours."""
    n = int(lab.max()) + 1
    area = np.bincount(lab.ravel(), minlength=n).astype(np.float64)
    mean = np.stack([np.bincount(lab.ravel(), v.ravel(), n) for v in x], 1) / area[:, None]

    def gap(i: np.ndarray | int, j: np.ndarray) -> np.ndarray:
        return area[i] * area[j] / (area[i] + area[j]) * ((mean[i] - mean[j]) ** 2).sum(1)

    dist = np.full((n, n), np.inf)  # inf where two regions don't touch
    p = np.concatenate([lab[1:].ravel(), lab[:, 1:].ravel()])
    q = np.concatenate([lab[:-1].ravel(), lab[:, :-1].ravel()])
    p, q = p[p != q], q[p != q]
    dist[p, q] = dist[q, p] = gap(p, q)
    mate = dist.argmin(1)
    low = dist[np.arange(n), mate]
    to = np.arange(n)
    while True:
        i = int(low.argmin())
        j = int(mate[i])
        if low[i] > limit or np.isinf(low[i]):
            break
        touch = np.isfinite(dist[i]) | np.isfinite(dist[j])
        touch[[i, j]] = False
        mean[i] = (mean[i] * area[i] + mean[j] * area[j]) / (area[i] + area[j])
        area[i] += area[j]
        near = np.flatnonzero(touch)
        new = gap(i, near)
        dist[j] = dist[:, j] = dist[i] = dist[:, i] = np.inf
        dist[i, near] = dist[near, i] = new
        low[j] = np.inf
        lost = np.append(near[(mate[near] == i) | (mate[near] == j)], i)
        mate[lost] = dist[lost].argmin(1)
        low[lost] = dist[lost, mate[lost]]
        closer = (new < low[near]) | ((new == low[near]) & (i < mate[near]))
        low[near[closer]], mate[near[closer]] = new[closer], i
        to[to == j] = i
    return np.unique(to[lab], return_inverse=True)[1].reshape(lab.shape)


def region_map(rasters: np.ndarray, cal: PowerCalibration, theme: np.ndarray, noise: np.ndarray,
               drift: np.ndarray | None = None, merge: float = 80.0, margin: float = 2.0,
               box_margin: float = -5.0, model_error: float = 0.02, max_misfit: float = 16.0,
               max_spread: float = 2.5, min_rows: int = 10, min_bins: int = 2,
               max_area: float = 0.3, min_fill: float = 0.5, tree: Layout | None = None,
               grey_margin: float = 4.0, areas: np.ndarray | None = None) -> RegionMap:
    """(K, H, W) folded power rasters (one per harmonic, active area) -> RegionMap.

    1. `segment_boxes` cuts the frame into flat areas, without looking at colour.
    2. Each area is judged once, on its mean power: chi-square against every theme colour.
    3. Background = the neutral that explains the most area; it also says dark or light mode.
    4. An area gets an accent only if it is box-like (fills >= min_fill of its bounding box, at
       most max_area of the frame), flat (spread <= max_spread x noise, so text is left alone),
       close to the accent's predicted power (max_misfit), and further from every neutral by
       more than `margin`. A clean button-sized box (filled, 2-10 % of the height, at most 35 %
       of the width) is usually an accent, so it only has to clear `box_margin`: below zero, a
       tie or a slightly better grey still goes to the accent. Raise it to `margin` for pages
       with many grey buttons.
    Everything else is background in `labels`, and its most likely grey in `layout`.
    `noise` is the relative noise of one bin per harmonic (std / mean inside a calibration
    patch); `drift` the per-harmonic level shift from `blanking_lock`. With a `tree` from
    `layout_tree`, an area keeps its own grey in `layout` only when that grey beats the one its
    panel is mostly made of by `grey_margin`; accents are not touched by it. `areas` takes the
    ids of an earlier `segment_boxes` call instead of cutting the frame again."""
    theme = np.unique(np.asarray(theme, np.uint8).reshape(-1, 3), axis=0)
    neu = is_neutral(theme)
    if not neu.any():  # a page tinted all over still has a background: its least colourful entry
        neu[np.hypot(*srgb_to_lab(theme)[:, 1:].T).argmin()] = True
    ni, ai = np.where(neu)[0], np.where(~neu)[0]
    noise = np.asarray(noise, np.float64)
    r = np.asarray(rasters, np.float64)
    lab = segment_boxes(r, noise, merge) if areas is None else areas
    if drift is not None:
        r = r - np.asarray(drift)[:, None, None]
    h, w = lab.shape
    flat = lab.ravel()
    area = np.bincount(flat).astype(np.float64)
    mean = np.stack([np.bincount(flat, x.ravel()) for x in r], 1) / area[:, None]
    var = np.stack([np.bincount(flat, x.ravel() ** 2) for x in r], 1) / area[:, None] - mean ** 2
    spread = (np.sqrt(np.maximum(var, 0)) / np.maximum(mean, 1e-9) / noise).max(1)
    mu = cal.predict(theme)  # (M, K)
    s2 = cal.sigma ** 2 + (model_error * mu) ** 2 + (noise * mu) ** 2 / area[:, None, None]
    chi = ((mean[:, None] - mu) ** 2 / s2).sum(2)  # (regions, M)
    bg = int(ni[np.argmax(np.bincount(chi[:, ni].argmin(1), area, len(ni)))])
    n = len(area)
    y, x = np.divmod(np.arange(h * w), w)
    y0, y1, x0, x1 = np.full(n, h), np.zeros(n, int), np.full(n, w), np.zeros(n, int)
    np.minimum.at(y0, flat, y)
    np.maximum.at(y1, flat, y + 1)
    np.minimum.at(x0, flat, x)
    np.maximum.at(x1, flat, x + 1)
    colour, conf, regions = np.full(n, bg), np.zeros(n), []
    if len(ai):
        fill = area / ((y1 - y0) * (x1 - x0))
        button = ((fill >= 0.7) & (y1 - y0 >= 0.02 * h) & (y1 - y0 <= 0.1 * h)
                  & (x1 - x0 <= 0.35 * w))
        best = ai[chi[:, ai].argmin(1)]
        gain = chi[:, ni].min(1) - chi[np.arange(n), best]
        keep = ((y1 - y0 >= min_rows) & (x1 - x0 >= min_bins) & (area <= max_area * h * w)
                & (area >= min_fill * (y1 - y0) * (x1 - x0)) & (spread <= max_spread)
                & (chi[np.arange(n), best] <= max_misfit)
                & (gain > np.where(button, box_margin, margin)))
        colour[keep] = best[keep]
        # a button-shaped box starts from box_margin: ties get a low but non-zero confidence
        conf[keep] = 1.0 - np.exp(-(gain - np.where(button, min(box_margin, 0.0), 0.0))[keep] / 4)
        regions = [Region((int(y0[i]), int(y1[i])), (int(x0[i]), int(x1[i])), int(best[i]),
                          float(conf[i])) for i in np.where(keep)[0]]
    luma = float(theme[bg].astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722]))
    grey = ni[chi[:, ni].argmin(1)]
    labels, confidence = colour[lab], conf[lab]
    layout = np.where(conf > 0, colour, grey)[lab]
    for g in regions:  # square off ragged edges: accents are boxes
        box = np.s_[g.rows[0]:g.rows[1], g.bins[0]:g.bins[1]]
        i = labels[box] == g.colour
        if i.mean() >= 0.7:
            gap = confidence[box] == 0
            labels[box][gap] = layout[box][gap] = g.colour
            confidence[box][gap] = g.confidence
    if tree is not None:
        m = int(tree.labels.max()) + 1
        votes = np.stack([np.bincount(tree.labels.ravel(), layout.ravel() == c, m)
                          for c in ni], 1)
        panel = ni[votes.argmax(1)][tree.labels]
        own, other = chi[lab, layout], chi[lab, panel]
        layout = np.where((confidence == 0) & (other - own <= grey_margin), panel, layout)
    return RegionMap(theme, bg, luma < 128, labels, confidence, regions, layout,
                     tree.panels if tree is not None else [])
