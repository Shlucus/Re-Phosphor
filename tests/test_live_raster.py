"""raster.method: live. A leak far below the noise goes through the whole pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from test_clear import FREQ, FS, HGT, HT, VT, H, W, leak, screen

from rephos.io_utils import read_json, write_iq
from rephos.pipeline import Pipeline
from rephos.raster.live_fold import NoPicture, _even


def likeness(frame: np.ndarray) -> float:
    return float(np.corrcoef(np.hypot(*frame).ravel(), screen().ravel())[0, 1])


@pytest.fixture
def pipeline(make_cfg, tmp_path):
    def _make(x: np.ndarray, **more) -> Pipeline:
        write_iq(tmp_path / "leak.cf32", x)
        return Pipeline(make_cfg(tmp_path / "leak.cf32", **{
            "raster.method": "live", "capture.sample_rate_sps": FS, "capture.center_freq_hz": FREQ,
            "target.resolution": [W, HGT], "target.h_total": HT, "target.v_total": VT,
            "target.pixel_clock_hz": 40e6, "stack.n_frames": 1, **more}), log=lambda m: None)

    return _make


def test_a_picture_far_below_the_noise_comes_out_in_place(pipeline):
    p = pipeline(leak(8, -14, spur=3.0))
    p.run()
    frame = np.load(p.run_dir / "02_stack" / "complex_ref.npy")
    assert frame.shape == (2, HGT, W)
    assert likeness(frame) > 0.75
    m = read_json(p.run_dir / "01_raster" / "sync_meta.json")["measured"]
    assert m["harmonic"] == H and m["other_tones_removed"] >= 1
    assert abs(m["pixel_clock_ppm"] + 4.0) < 1.0       # leak() is 4 ppm slow, the tuner 0.5 fast


def test_whole_raster_and_width(pipeline):
    p = pipeline(leak(5, -8), **{"raster.full_frame": True, "raster.output": "magnitude"})
    p.run()
    full = np.load(p.run_dir / "02_stack" / "stacked.npy")
    assert full.shape == (VT, HT)
    p = pipeline(leak(5, -8), **{"raster.width": 400, "raster.output": "magnitude"})
    p.run()
    half = np.load(p.run_dir / "02_stack" / "stacked.npy")
    assert half.shape == (HGT, 400)
    assert np.corrcoef(half.ravel(), screen()[:, 1::2].ravel())[0, 1] > 0.75
    assert np.corrcoef(full[:HGT, :W].ravel(), screen().ravel())[0, 1] > 0.75


def test_noise_is_not_passed_off_as_a_picture(pipeline):
    rng = np.random.default_rng(1)
    n = int(5 * FS)
    with pytest.raises(NoPicture, match="center_freq_hz"):
        pipeline(rng.standard_normal(n) + 1j * rng.standard_normal(n)).run()


def test_a_missing_frequency_is_pointed_out(make_cfg):
    assert any("center_freq_hz" in w for w in
               make_cfg(**{"raster.method": "live", "capture.center_freq_hz": None}).warnings())


def test_even_blocks_keep_every_sample():
    x = np.arange(103)
    out = list(_even(np.split(x, [3, 40, 41, 90]), 25))
    assert [len(b) for b in out] == [25, 25, 25, 25, 3]
    assert np.array_equal(np.concatenate(out), x)
