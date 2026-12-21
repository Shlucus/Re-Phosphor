"""Live-view restore: fold simulator and FoldNet (train, save, load, restore). Needs torch."""

from __future__ import annotations

import numpy as np
import pytest

from rephos.restore.foldsim import FoldSimSpec, add_noise, fold_view, leak, make_pair, normalise

torch = pytest.importorskip("torch")

from rephos.restore.foldnet import (  # noqa: E402
    FoldNet,
    FoldTrainSpec,
    load_foldnet,
    restore_view,
    to_pixel_grid,
    train_foldnet,
)


def test_make_pair_shapes_and_ranges():
    rng = np.random.default_rng(0)
    for _ in range(5):
        view, target, bin_px = make_pair(rng, 48, 96)
        assert view.shape == target.shape == (48, 96)
        assert view.dtype == target.dtype == np.float32
        assert 0.0 <= target.min() and target.max() <= 1.0
        assert 1.5 / 4 - 1e-6 <= bin_px <= 24.0
        noisy = add_noise(rng, view, bin_px)
        assert noisy.shape == view.shape and np.isfinite(noisy).all()


def test_flat_screen_leaks_a_flat_line():
    """A uniform grey line encodes to the same TMDS pattern along the line (after the first
    word), so its leak is flat; a bar on it shows up where the bar is."""
    from rephos.restore.degrade import LaneModel

    rgb = np.full((4, 200, 3), 0x10, np.uint8)
    z = leak(rgb, 8, LaneModel.equal())
    flat = fold_view(z, 8.0, 1, 0.0)
    assert np.ptp(flat[:, 40:160]) < 1e-3 * flat.mean() + 1e-6
    rgb[:, 90:110] = 0x55
    bar = fold_view(leak(rgb, 8, LaneModel.equal()), 8.0, 1, 0.0)
    assert np.abs(bar[:, 95:105] - flat[:, 95:105]).mean() > 10 * np.abs(
        bar[:, 20:40] - flat[:, 20:40]).mean()


def test_bins_are_held_across_their_pixels():
    z = (np.random.default_rng(1).standard_normal((3, 64))
         + 1j * np.random.default_rng(2).standard_normal((3, 64))).astype(np.complex64)
    v = fold_view(z, 16.0, 2, 0.5)            # 8 px bins
    assert len(np.unique(v[0, 8:16])) == 1


def test_normalise_survives_a_flat_view():
    assert np.abs(normalise(np.full((10, 10), 7.0, np.float32))).max() == 0.0
    v = normalise(np.random.default_rng(0).normal(5, 2, (64, 64)).astype(np.float32))
    assert abs(float(np.median(v))) < 0.05 and np.abs(v).max() <= 8.0


def test_pixel_grid_reports_bin_width():
    grid, bin_px = to_pixel_grid(np.arange(12, dtype=np.float32).reshape(2, 6), 24)
    assert grid.shape == (2, 24) and bin_px == 4.0
    assert (grid[0, :4] == 0).all() and (grid[0, 4:8] == 1).all()


def test_restore_keeps_odd_sizes():
    m = FoldNet(width=4).eval()
    out = restore_view(m, np.random.default_rng(0).random((37, 51)).astype(np.float32), 4.0)
    assert out.shape == (37, 51) and 0.0 <= out.min() and out.max() <= 1.0


def test_train_save_load_roundtrip(tmp_path):
    spec = FoldTrainSpec(steps=2, batch=2, patch=(32, 48), pool=4, refresh=1, width=4)
    sim = FoldSimSpec(px_per_sample=(2.0, 8.0))
    model = train_foldnet(spec, tmp_path / "f.pt", sim, log=lambda m: None)
    again = load_foldnet(tmp_path / "f.pt")
    x = np.random.default_rng(3).random((40, 56)).astype(np.float32)
    assert np.allclose(restore_view(model, x, 4.0), restore_view(again, x, 4.0), atol=1e-6)


def test_deinterfere_removes_stripes_keeps_bars():
    from rephos.live.folder import deinterfere

    y, x = np.mgrid[0:300, 0:100].astype(np.float32)
    bars = ((x // 10) % 2 == 0).astype(np.float32)            # screen content: vertical bars
    bars[100:140, 20:60] += 1.0                               # and a box
    stripes = 0.5 * np.sin(2 * np.pi * (2 * y / 300 + 7 * x / 100))
    clean = deinterfere(bars + stripes)
    assert np.abs(clean - bars).std() < 0.25 * stripes.std()
    assert np.abs(deinterfere(bars) - bars).max() < 0.2
