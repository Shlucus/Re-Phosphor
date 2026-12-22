"""Power-only colour map (non-coherent receivers) and the themed test screens."""

from __future__ import annotations

import numpy as np

from rephos.colorize.palette import delta_e
from rephos.colorize.powermap import (
    PowerCalibration,
    ThemeDecoder,
    box_mean,
    grey_distance,
    is_neutral,
    region_map,
    theme_map,
)
from rephos.colorize.screens import THEMES, calibration_patches, patch_card, ui_screen

K = (5, 7)


def _truth() -> PowerCalibration:
    rng = np.random.default_rng(3)
    w = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))
    return PowerCalibration(K, w * 4, np.array([50.0, 80.0]), np.ones(2))


def test_fit_recovers_power_model():
    true = _truth()
    rgb = calibration_patches(seed=1, n=200)
    rng = np.random.default_rng(0)
    p = true.predict(rgb) + rng.normal(0, 1.0, (len(rgb), 2))
    cal = PowerCalibration.fit(p, rgb, K, restarts=4)
    test = np.random.default_rng(9).integers(0, 256, (300, 3)).astype(np.uint8)
    err = cal.predict(test) - true.predict(test)
    assert np.all(cal.r2 > 0.98)
    assert np.sqrt(np.mean(err ** 2)) < 0.05 * true.predict(test).std()
    assert 0.7 < cal.sigma.mean() < 1.4
    back = PowerCalibration.from_dict(cal.to_dict())
    np.testing.assert_allclose(back.predict(test), cal.predict(test))


def test_theme_decoder_picks_theme_colours_and_holds_neutral_fpr():
    cal = _truth()
    theme = THEMES[0].colours
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(theme), 2000)
    p = cal.predict(theme[idx]) + rng.normal(0, 1.0, (2000, 2))
    dec = ThemeDecoder(cal, theme)
    dec.tune_bias(p[:1000], theme[idx[:1000]], max_fpr=0.02)
    _, rgb = dec(p[1000:])
    gt = theme[idx[1000:]]
    assert np.mean(np.all(rgb == gt, 1)) > 0.8
    assert np.mean(~is_neutral(rgb[is_neutral(gt)])) <= 0.05


def test_grey_distance_small_for_greys():
    cal = _truth()
    greys = np.repeat(np.arange(0, 256, 17, dtype=np.uint8)[:, None], 3, 1)
    assert grey_distance(cal, cal.predict(greys)).max() < 1e-6


def test_box_mean_matches_naive():
    a = np.random.default_rng(0).normal(size=(9, 7))
    b = box_mean(a, 3, 3)
    p = np.pad(a, 1, mode="edge")
    naive = np.array([[p[i:i + 3, j:j + 3].mean() for j in range(7)] for i in range(9)])
    np.testing.assert_allclose(b, naive)


def test_theme_map_on_noisy_raster():
    cal = _truth()
    t = THEMES[2]
    img = ui_screen(t, 640, 480, seed=0)
    px = 8
    u, inv = np.unique(img.reshape(-1, 3), axis=0, return_inverse=True)
    mu = cal.predict(u)[inv.ravel()].reshape(480, 640 // px, px, 2).mean(2)
    rng = np.random.default_rng(2)
    ras = np.moveaxis(mu, -1, 0) + rng.normal(0, 3.0, (2, 480, 640 // px))
    dec = ThemeDecoder(cal, t.colours)
    pred = dec.theme[theme_map(ras, dec, (8, 2), noise_scale=3.0)]
    truth = img[:, px // 2::px]
    uni = np.all(img.reshape(480, 640 // px, px, 3) == truth[:, :, None], axis=(2, 3))
    g, q = truth[uni], pred[uni]
    # near-identical theme greys may swap (tiny colour error); accents must come out right
    assert delta_e(q, g).mean() < 10
    acc = ~is_neutral(g)
    assert np.mean(np.all(q[acc] == g[acc], 1)) > 0.75  # 2 of its accents nearly collide here


def test_screens_use_only_theme_colours():
    for i, t in enumerate(THEMES):
        img = ui_screen(t, 400, 300, seed=i)
        used = np.unique(img.reshape(-1, 3), axis=0)
        assert {tuple(c) for c in used} <= {tuple(c) for c in t.colours}, t.name
    card = patch_card(calibration_patches(0), 800, 600)
    assert card.shape == (600, 800, 3) and len(np.unique(card.reshape(-1, 3), axis=0)) > 50


def test_region_map_is_conservative_and_finds_accent_boxes():
    cal = _truth()
    t = THEMES[2]
    img = ui_screen(t, 640, 480, seed=0)
    px = 8
    u, inv = np.unique(img.reshape(-1, 3), axis=0, return_inverse=True)
    mu = cal.predict(u)[inv.ravel()].reshape(480, 640 // px, px, 2).mean(2)
    rng = np.random.default_rng(2)
    ras = np.moveaxis(mu, -1, 0) + rng.normal(0, 3.0, (2, 480, 640 // px))
    rm = region_map(ras, cal, t.colours, bin_noise=np.array([3.0, 3.0]), px_per_bin=px)
    assert rm.dark and is_neutral(rm.theme[rm.background]) and rm.theme[rm.background][0] < 64
    truth = img[:, px // 2::px]
    uni = np.all(img.reshape(480, 640 // px, px, 3) == truth[:, :, None], axis=(2, 3))
    g, p = truth[uni], rm.rgb()[uni]
    acc = ~is_neutral(g)
    assert np.mean(~is_neutral(p[~acc])) < 0.03  # few greys painted
    assert np.mean(np.all(p[acc] == g[acc], 1)) > 0.5
    assert rm.regions and all(0 < r.confidence <= 1 for r in rm.regions)
