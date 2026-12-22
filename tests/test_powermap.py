"""Power-only colour map (non-coherent receivers) and the themed test screens."""

from __future__ import annotations

import numpy as np
import pytest

from rephos.colorize import powermap
from rephos.colorize.palette import delta_e
from rephos.colorize.powermap import (
    PowerCalibration,
    ThemeDecoder,
    blanking_lock,
    blanking_mask,
    box_mean,
    fit_gain,
    grey_distance,
    is_neutral,
    layout_tree,
    level_by_blanking,
    region_map,
    segment_boxes,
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


def test_region_map_takes_a_theme_without_any_grey():
    cal = _truth()
    theme = np.array([[0, 43, 54], [181, 137, 0], [38, 139, 210]], np.uint8)  # tinted page
    img = np.zeros((120, 40), int)
    img[32:44, 4:12] = 2
    rng = np.random.default_rng(0)
    ras = np.moveaxis(cal.predict(theme)[img], -1, 0) * (1 + rng.normal(0, 0.05, (2, 120, 40)))
    rm = region_map(ras, cal, theme, np.array([0.05, 0.05]))
    assert rm.dark and tuple(rm.theme[rm.background]) == (0, 43, 54)
    assert np.all(rm.rgb()[32:44, 4:12] == theme[2])


def test_region_map_is_conservative_and_finds_accent_boxes():
    cal = _truth()
    t = THEMES[2]
    img = ui_screen(t, 640, 480, seed=0)
    px = 8
    u, inv = np.unique(img.reshape(-1, 3), axis=0, return_inverse=True)
    mu = cal.predict(u)[inv.ravel()].reshape(480, 640 // px, px, 2).mean(2)
    rng = np.random.default_rng(2)
    ras = np.moveaxis(mu, -1, 0) * (1 + rng.normal(0, 0.05, (2, 480, 640 // px)))
    drift = np.array([0.1, -0.1]) * ras.mean((1, 2))  # receiver level moved since calibration
    rm = region_map(ras + drift[:, None, None], cal, t.colours, np.array([0.05, 0.05]), drift)
    assert rm.dark and is_neutral(rm.theme[rm.background]) and rm.theme[rm.background][0] < 64
    truth = img[:, px // 2::px]
    uni = np.all(img.reshape(480, 640 // px, px, 3) == truth[:, :, None], axis=(2, 3))
    g, p = truth[uni], rm.rgb()[uni]
    acc = ~is_neutral(g)
    assert np.mean(~is_neutral(p[~acc])) < 0.03  # few greys painted
    assert np.mean(np.all(p[acc] == g[acc], 1)) > 0.5
    assert rm.regions and all(0 < r.confidence <= 1 for r in rm.regions)
    q = rm.layout_rgb()[uni]
    assert np.array_equal(q[~is_neutral(p)], p[~is_neutral(p)])  # same accents
    exact = [np.mean(np.all(v[~acc] == g[~acc], 1)) for v in (p, q)]
    assert exact[1] > exact[0] + 0.1  # panels and cards come out as their own greys


def test_blanking_lock_finds_origin_and_drift_whatever_the_picture():
    rng = np.random.default_rng(3)
    mask = blanking_mask(120, 40, 100, 30)
    blank = rng.normal(100, 15, (120, 40))
    template = np.where(mask, blank, rng.normal(100, 30, (120, 40)))
    frame = np.where(mask, blank, rng.normal(130, 30, (120, 40))) + 12
    seen = np.roll(frame, (77, 9), (0, 1)) + rng.normal(0, 5, (120, 40))
    origin, drift = blanking_lock(seen, template, mask)
    assert origin == (77, 9) and abs(drift - 12) < 1


def test_segment_boxes_keeps_boxes_whole():
    rng = np.random.default_rng(4)
    clean = np.full((2, 80, 40), 100.0)
    clean[0, 20:40, 5:15] = 130
    clean[1, 48:68, 20:35] = 70  # visible in one harmonic only
    lab = segment_boxes(clean * (1 + rng.normal(0, 0.05, clean.shape)), np.array([0.05, 0.05]))
    a, b, bg = lab[30, 10], lab[60, 25], lab[5, 30]
    assert len({a, b, bg}) == 3
    assert np.mean(lab[20:40, 5:15] == a) > 0.95 and np.mean(lab[48:68, 20:35] == b) > 0.95


def test_layout_tree_finds_a_faint_sidebar_that_is_split_by_its_selected_item():
    rng = np.random.default_rng(5)
    clean = np.full((2, 240, 30), 100.0)
    clean[0, 24:, :8] = 102.5  # sidebar: half a noise step
    clean[1, 24:, :8] = 97.5
    clean[:, 96:120, :8] = 150  # selected item
    clean[0, :24] = 80  # title bar
    r = clean * (1 + rng.normal(0, 0.05, clean.shape))
    t = layout_tree(r, np.array([0.05, 0.05]))
    assert (0, 24, 0, 30) in t.panels
    assert any(b[0] == 24 and b[1] == 240 and b[2] == 0 and abs(b[3] - 8) <= 1 for b in t.panels)
    assert t.labels.shape == (240, 30)


def test_layout_tree_changes_greys_only():
    cal, t, px = _truth(), THEMES[2], 16
    img = ui_screen(t, 640, 480, seed=0)
    u, inv = np.unique(img.reshape(-1, 3), axis=0, return_inverse=True)
    mu = cal.predict(u)[inv.ravel()].reshape(480, 640 // px, px, 2).mean(2)
    r = np.moveaxis(mu, -1, 0) * (1 + np.random.default_rng(6).normal(0, 0.05,
                                                                     (2, 480, 640 // px)))
    noise = np.array([0.05, 0.05])
    a = region_map(r, cal, t.colours, noise)
    b = region_map(r, cal, t.colours, noise, tree=layout_tree(r, noise))
    assert np.array_equal(a.labels, b.labels) and np.array_equal(a.confidence, b.confidence)
    assert b.panels and not a.panels
    assert is_neutral(b.layout_rgb()[b.confidence == 0]).all()


def test_blanking_beside_each_row_takes_out_drift_and_measures_noise():
    rng = np.random.default_rng(0)
    tpl = np.full((2, 120, 40), 100.0)
    clean = tpl.copy()
    clean[:, 20:60, 5:15] = 140.0
    slow = 30 * np.sin(np.arange(120) / 25)[:, None] + np.array([50.0, -20.0])[:, None, None]
    noisy = clean + slow + rng.normal(0, 2.0, clean.shape)
    active, base, noise = level_by_blanking(noisy, tpl, 100, 28, noise_factor=1.0)
    np.testing.assert_allclose(base, 100)
    assert np.abs(active - clean[:, :100, :28]).mean() < 2.2
    np.testing.assert_allclose(noise, 0.02 * 100 / active.mean((1, 2)), rtol=0.15)


def test_gain_is_found_from_the_page_itself():
    cal = _truth()
    theme = THEMES[0].colours
    areas = np.repeat(np.arange(len(theme)), 200).reshape(-1, 20)
    true, base = np.array([1.3, 0.88]), np.array([60.0, 90.0])
    page = np.stack([cal.predict(theme)[areas][..., i] for i in range(2)])
    page = base[:, None, None] + (page - base[:, None, None]) * true[:, None, None]
    got = fit_gain(page, areas, cal, theme, base)
    np.testing.assert_allclose(got, true, rtol=0.04)
    np.testing.assert_allclose(fit_gain(page, areas, cal, theme, base, start=got), got)


def test_compiled_and_python_merging_agree(monkeypatch):
    if powermap.merge_tiles is None:
        pytest.skip("installed without the C file")
    rng = np.random.default_rng(5)
    for k in (1, 2, 3):
        r = np.full((k, 122, 30), 100.0)
        r[:, 20:60, 5:20] = 130
        r = r * (1 + rng.normal(0, 0.05, r.shape))
        for x in (r, np.round(r / 20) * 20):  # the second one is full of ties
            a = powermap.segment_boxes(x, np.full(k, 0.05))
            with monkeypatch.context() as m:
                m.setattr(powermap, "merge_tiles", None)
                assert np.array_equal(a, powermap.segment_boxes(x, np.full(k, 0.05)))


def test_wide_rasters_get_a_layout_too():
    r = np.full((2, 540, 200), 100.0)
    r[:, :60] = 150  # title bar
    r[:, 60:, :50] = 70  # sidebar
    r *= 1 + np.random.default_rng(0).normal(0, 0.05, r.shape)
    out = powermap.layout_tree(r, np.full(2, 0.05))
    assert out.labels.shape == r.shape[1:]
    top, side, page = out.labels[30, 100], out.labels[300, 20], out.labels[300, 150]
    assert len({top, side, page}) == 3
    assert (out.labels[72:, :48] == side).mean() > 0.95
