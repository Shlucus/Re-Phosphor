"""Live-view restore: fold simulator and FoldNet (train, save, load, restore). Needs torch."""

from __future__ import annotations

import numpy as np
import pytest

from rephos.restore.foldsim import (
    OUT_UP,
    FoldSimSpec,
    fold_view,
    leak,
    make_frame,
    noisy_slices,
)

torch = pytest.importorskip("torch")

from rephos.restore.foldnet import (  # noqa: E402
    FoldNet,
    FoldTrainSpec,
    load_foldnet,
    restore_slices,
    train_foldnet,
)


def test_frame_and_slices_shapes():
    rng = np.random.default_rng(0)
    fr = make_frame(rng)
    h, nb = fr.clean.shape
    assert 128 <= nb <= 320 and fr.target.shape == (h, OUT_UP * nb)
    assert 0.0 <= fr.target.min() and fr.target.max() <= 1.0
    assert 1.4 <= fr.bin_px <= 10.1
    sl = noisy_slices(rng, fr.clean, 4)
    assert sl.shape == (4, h, nb) and np.isfinite(sl).all()


def test_slices_average_down_their_noise():
    rng = np.random.default_rng(1)
    clean = np.zeros((64, 64), np.float32)
    clean[:, 32:] = 1.0
    spec = FoldSimSpec(snr=(4.0, 4.0), stripes=(0.0, 0.0), interference=(0.0, 0.0),
                       sparkle=0.0)
    sl = noisy_slices(rng, clean, 4, spec)
    one = float(np.std(sl[0] - clean))
    mean = float(np.std(sl.mean(axis=0) - clean))
    assert 1.6 < one / mean < 2.4                     # sqrt(4) = 2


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


def test_restore_keeps_odd_sizes_and_any_slice_count():
    m = FoldNet(slices=4, width=4).eval()
    rng = np.random.default_rng(0)
    for k in (1, 3, 4, 6):
        out = restore_slices(m, rng.random((k, 37, 51)).astype(np.float32), 4.0, width=203)
        assert out.shape == (37, 203) and 0.0 <= out.min() and out.max() <= 1.0


def test_train_save_load_roundtrip(tmp_path):
    spec = FoldTrainSpec(steps=2, batch=2, crop=(32, 128), pool=2, refresh=1, width=4,
                         reader_steps=2)
    model = train_foldnet(spec, tmp_path / "f.pt", log=lambda m: None)
    again = load_foldnet(tmp_path / "f.pt")
    x = np.random.default_rng(3).random((4, 40, 56)).astype(np.float32)
    assert np.allclose(restore_slices(model, x, 4.0), restore_slices(again, x, 4.0), atol=1e-6)


def test_deinterfere_removes_stripes_keeps_bars():
    from rephos.live.folder import deinterfere

    y, x = np.mgrid[0:300, 0:100].astype(np.float32)
    bars = ((x // 10) % 2 == 0).astype(np.float32)            # screen content: vertical bars
    bars[100:140, 20:60] += 1.0                               # and a box
    stripes = 0.5 * np.sin(2 * np.pi * (2 * y / 300 + 7 * x / 100))
    clean = deinterfere(bars + stripes)
    assert np.abs(clean - bars).std() < 0.25 * stripes.std()
    assert np.abs(deinterfere(bars) - bars).max() < 0.2


def test_visible_glyphs_skip_covered_text():
    from PIL import Image

    from rephos.restore.desktop import READER_CHARS, _Draw
    from rephos.restore.foldsim import _font, font_paths

    im = Image.new("RGB", (200, 60), (0, 0, 0))
    d = _Draw(im, True)
    f = _font(font_paths()[0], 30)
    d.text((5, 5), "AB", fill=(255, 255, 255), font=f)
    x1 = 5 + f.getlength("A")
    d.rectangle([x1, 0, 200, 60], fill=(0, 0, 0))            # a window covers the B
    g, size = d.visible_glyphs()
    assert [READER_CHARS[int(c)] for c in g[:, 0]] == ["A"]
    assert size.max() == 30 and (size > 0).sum() > 20
    d.text((5, 40), "...", fill=(255, 255, 255), font=_font(font_paths()[0], 12))
    g, size = d.visible_glyphs()          # text without letters or digits drawn last
    assert len(g) == 1 and size.max() == 30


def test_glyph_crops_read_mirrored_images_back_unmirrored():
    from rephos.restore.charreader import GLYPH, crop_glyphs

    img = torch.zeros(1, 1, 20, 40)
    img[0, 0, 4:16, 6:9] = 1.0                                # left stroke of a box 5..15
    box = torch.tensor([[0.0, 5, 4, 15, 16]])
    a = crop_glyphs(img, box)
    m = torch.tensor([[0.0, 40 - 15, 4, 40 - 5, 16]])          # same box after a mirror
    b = crop_glyphs(img.flip(-1), m, torch.tensor([True]))
    assert a.shape == (1, 1, GLYPH, GLYPH)
    assert torch.allclose(a, b, atol=1e-5)
    assert a[..., : GLYPH // 2].sum() > 5 * a[..., GLYPH // 2:].sum()


def test_saved_weights_are_the_running_mean(tmp_path):
    def run(average):
        spec = FoldTrainSpec(steps=6, batch=2, crop=(32, 48), pool=4, width=4, threads=1,
                             read_weight=0.0, average=average)
        m = train_foldnet(spec, tmp_path / "f.pt", log=lambda _: None)
        return next(m.parameters()).clone()
    last, mean = run(0.0), run(0.999)
    assert last.shape == mean.shape and not last.equal(mean) and (last - mean).abs().max() < 0.1
