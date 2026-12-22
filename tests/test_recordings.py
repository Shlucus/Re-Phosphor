import numpy as np
import pytest

from rephos.restore.foldsim import OUT_UP, _gauss_rows, content
from rephos.restore.recordings import RecordingLibrary, finer

PX = 16


def leak(img: np.ndarray, start: int = 0) -> np.ndarray:
    """(628, 66) complex raster of a screen whose level is its grey, read at the bins' centres."""
    full = np.full((628, 1056), 0.2 + 0.1j, np.complex64)
    full[:600, :800] = content(img) * (1 - 0.5j) + 0.4
    return _gauss_rows(full, 0.4 * PX)[:, (np.arange(66) * PX + PX // 2 + start) % 1056]


@pytest.fixture
def folder(tmp_path):
    img = np.full((600, 800, 3), 30, np.uint8)
    img[100:300, 200:360] = 200
    img[400:500, 480:640] = 120
    z = leak(img)
    rng = np.random.default_rng(0)
    noise = 0.02 * (rng.standard_normal((4, *z.shape)) + 1j * rng.standard_normal((4, *z.shape)))
    np.savez(tmp_path / "a.npz", z=(z + noise).astype(np.complex64), img=img, fit=0.9)
    np.savez(tmp_path / "bad.npz", z=(z + noise).astype(np.complex64), img=img, fit=0.05)
    return tmp_path


def test_finer_reads_between_the_bins():
    img = np.zeros((600, 800, 3), np.uint8)
    img[:, 300:500] = 255
    z = leak(img)
    fine = finer(z, 4)
    assert fine.shape == (628, 264)
    want = leak(img, 6 - PX // 2 + 0)                        # centres at 16 n + 6: fine bin 4 n + 1
    assert np.abs(fine[:, 1::4] - want).max() < 0.05


def test_frames_line_up_with_the_screen(folder):
    lib = RecordingLibrary(folder)
    assert len(lib) == 1                                     # the badly placed one is left out
    rng = np.random.default_rng(1)
    for fr in (lib.frame(0), lib.draw(rng), lib.draw(rng)):
        assert fr.slices.shape[0] == 4 and fr.bin_px == 4.0
        assert fr.target.shape == (600, OUT_UP * fr.clean.shape[1])
        seen = np.repeat(fr.clean, OUT_UP, 1)
        assert np.corrcoef(seen.ravel(), fr.target.ravel())[0, 1] > 0.95


def test_trains_on_recordings(folder, tmp_path):
    pytest.importorskip("torch")
    from rephos.restore.foldnet import FoldTrainSpec, train_foldnet

    spec = FoldTrainSpec(steps=2, batch=2, crop=(32, 48), pool=8, width=4, threads=1,
                         read_weight=0.0, recordings=str(folder), recordings_share=1.0)
    train_foldnet(spec, tmp_path / "f.pt", log=lambda _: None)
    assert (tmp_path / "f.pt").exists()
