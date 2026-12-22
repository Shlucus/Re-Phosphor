import numpy as np
import pytest

from rephos.restore.screens import ScreenLibrary, app_of, held_out, recolour


@pytest.fixture
def folder(tmp_path):
    from PIL import Image

    for i in range(20):
        for j in range(1 + 5 * (i == 0)):                    # app0 has many more files
            img = np.full((90, 120, 3), 10 * i, np.uint8)
            img[20:40, 30:60] = (200, 30, 40)
            Image.fromarray(img).save(tmp_path / f"app{i}__{j}.png")
    return tmp_path


def test_split_is_by_app(folder):
    train, test = ScreenLibrary(folder), ScreenLibrary(folder, "test")
    assert train.apps and test.apps and not set(train.apps) & set(test.apps)
    assert len(train) + len(test) == len(ScreenLibrary(folder, "all")) == 25
    assert all(held_out(a) for a in test.apps)
    assert app_of("x/y/vscode__dark_1.png") == "vscode"


def test_draw_sizes_and_app_balance(folder):
    lib, rng = ScreenLibrary(folder, "all"), np.random.default_rng(0)
    assert lib.draw(rng, 60, 80).shape == (60, 80, 3)
    big = lib.draw(rng, 480, 640)
    assert big.shape == (480, 640, 3) and big.dtype == np.uint8
    first = [int(lib.draw(rng, 90, 120, augment=False)[0, 0, 0]) for _ in range(400)]
    assert first.count(0) < 60                               # 6 of 25 files, 1 of 20 apps


def test_recolour_keeps_greys_grey():
    grey = np.repeat(np.arange(0, 250, 10, dtype=np.uint8)[None, :, None], 3, 2)
    for seed in range(10):
        out = recolour(np.random.default_rng(seed), grey)
        assert (out.max(-1) == out.min(-1)).all()


def test_make_frame_from_real_screens(folder):
    from rephos.restore.foldsim import make_frame

    fr = make_frame(np.random.default_rng(1), glyphs=True, screens=ScreenLibrary(folder, "all"),
                    screens_share=1.0)
    assert len(fr.chars) == 0 and fr.weight.min() == 1.0
    assert fr.target.shape == (fr.clean.shape[0], 4 * fr.clean.shape[1])
    assert fr.target.max() > 0.3
