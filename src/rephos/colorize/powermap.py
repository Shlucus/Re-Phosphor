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

from dataclasses import dataclass, field

import numpy as np

from rephos.colorize.forward import lane_basis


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

    def rgb(self) -> np.ndarray:
        return self.theme[self.labels]


def region_map(rasters: np.ndarray, cal: PowerCalibration, theme: np.ndarray,
               bin_noise: np.ndarray, evidence: float = 2.5, margin: float = 1.0,
               smooth: tuple[int, int] = (8, 2), min_rows: int = 10, min_bins: int = 2,
               max_area: float = 0.3, min_fill: float = 0.5, max_aspect: float = 3.0,
               px_per_bin: float = 1.0) -> RegionMap:
    """(K, H, W) folded power rasters (one per harmonic, active area) -> RegionMap.

    1. Background: the theme neutral that best explains the median bin (UI frames are mostly
       one neutral), which also says dark or light mode.
    2. Per bin, accent evidence = best neutral chi-square - best accent chi-square, box-smoothed;
       connected areas above `evidence` are candidate boxes.
    3. A candidate is kept only if it is box-like (fill of its bounding box >= min_fill, not a
       thin sliver, at most max_area of the frame) and its pooled chi-square prefers one accent
       over every neutral by more than `margin` per bin. Its whole bounding box gets that accent.
    Everything else stays background: a missed accent costs less than a painted grey.
    `bin_noise` is the per-bin noise of each harmonic (e.g. std inside calibration patches)."""
    from scipy import ndimage

    theme = np.unique(np.asarray(theme, np.uint8).reshape(-1, 3), axis=0)
    neu = is_neutral(theme)
    mu = cal.predict(theme)  # (M, K)
    sig = np.sqrt(np.asarray(bin_noise, np.float64) ** 2 + cal.sigma ** 2)
    K, h, w = rasters.shape
    cost = np.zeros((h, w, len(theme)))
    for k in range(K):
        cost += ((rasters[k][..., None] - mu[None, None, :, k]) / sig[k]) ** 2
    ni, ai = np.where(neu)[0], np.where(~neu)[0]
    bg = int(ni[np.argmin(np.median(cost[..., ni].reshape(-1, len(ni)), 0))])
    labels = np.full((h, w), bg)
    conf = np.zeros((h, w))
    regions: list[Region] = []
    if len(ai) and len(ni):
        ev = box_mean(cost[..., ni].min(-1) - cost[..., ai].min(-1), *smooth)
        lab, _ = ndimage.label(ev > evidence)
        for i, sl in enumerate(ndimage.find_objects(lab), 1):
            m = lab[sl] == i
            area, hh, ww = int(m.sum()), sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if (hh < min_rows or ww < min_bins or area > max_area * h * w
                    or area < min_fill * hh * ww or hh > max_aspect * ww * px_per_bin):
                continue
            c = cost[sl][m].sum(0)
            a = int(ai[np.argmin(c[ai])])
            g = float(c[ni].min() - c[a]) / area
            if g <= margin:
                continue
            labels[sl] = a
            conf[sl] = 1.0 - np.exp(-g)
            regions.append(Region((sl[0].start, sl[0].stop), (sl[1].start, sl[1].stop), a,
                                  1.0 - float(np.exp(-g))))
    luma = float(theme[bg].astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722]))
    return RegionMap(theme, bg, luma < 128, labels, conf, regions)
