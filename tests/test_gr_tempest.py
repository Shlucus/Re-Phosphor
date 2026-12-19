"""raster.method=gr_tempest: offline frame sync, carrier de-rotation, blanking lock."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import quiet
from rephos.capture.synthetic import TINY_SAMPLE_RATE, TINY_TARGET, synth_iq
from rephos.config import Config
from rephos.io_utils import magnitude, write_iq
from rephos.pipeline import Pipeline, stage_dir
from rephos.raster.gr_tempest import GrTempestRaster, fft_upsample, find_blanking
from rephos.raster.tempestsdr_adapter import raster_builtin


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def drifted_capture(ppm: float, start_offset: int, snr_db: float = 0.0, seed: int = 3):
    """Monitor pixel clock off by `ppm`, capture starting mid-frame, carrier offset."""
    true = TINY_TARGET.model_copy(update={"pixel_clock_hz": TINY_TARGET.pixel_clock * (1 + ppm * 1e-6)})
    return synth_iq(true, TINY_SAMPLE_RATE, 40, seed=seed, snr_db=snr_db, freq_offset_hz=777.0,
                    blank_level=0.6, start_offset=start_offset)


def cfg_for(**raster) -> Config:
    return Config.model_validate({"target": TINY_TARGET.model_dump(),
                                  "raster": {"method": "gr_tempest", **raster}})


@pytest.mark.parametrize("ppm,offset", [(300, 777), (-500, 1234), (-200, 1500)])
def test_locks_where_builtin_rolls(ppm, offset):
    res = drifted_capture(ppm, offset)
    gt = res.patterns[0]
    g = GrTempestRaster(cfg_for(), TINY_SAMPLE_RATE)
    frames = [magnitude(f) for _, f in g.run(res.iq)]
    # Period measured to within a few ppm of the true clock error (frame gets shorter if faster).
    assert g.sync.period_ppm == pytest.approx(-ppm, abs=15)
    assert g.sync.blanking_confidence > 3
    # Every frame lands on the ground truth (no roll), first to last.
    assert corr(frames[0], gt) > 0.35 and corr(frames[-1], gt) > 0.35
    assert corr(np.mean(frames, 0), gt) > 0.7
    built = [magnitude(f) for _, f in raster_builtin(res.iq, cfg_for(), TINY_SAMPLE_RATE, False)]
    assert corr(np.mean(built, 0), gt) < 0.3  # naive pinned timing smears into mush


def test_carrier_offset_estimate_and_phase_continuity():
    res = drifted_capture(0, 0, snr_db=20)
    g = GrTempestRaster(cfg_for(), TINY_SAMPLE_RATE)
    frames = [f for _, f in g.run(res.iq)]
    line_rate = TINY_TARGET.line_rate_hz
    err = (g.sync.carrier_offset_hz_mod_line - 777.0 + line_rate / 2) % line_rate - line_rate / 2
    assert abs(err) < 20
    # De-rotated complex frames agree with each other, not just their magnitudes.
    a, b = (f[0] + 1j * f[1] for f in (frames[1], frames[-1]))
    coh = abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    assert coh > 0.9


def test_find_blanking_bright_and_dark_bands():
    rng = np.random.default_rng(0)
    for level in (0.0, 2.0):
        img = np.full((52, 80), level)
        img[:48, :64] = rng.random((48, 64))
        rolled = np.roll(img.ravel(), 7 * 80 + 13).reshape(52, 80)
        cx, ry, conf = find_blanking(rolled, 64, 48)
        assert (cx, ry) == (13, 7) and conf > 3


def test_fft_upsample_is_band_limited_interp():
    n = np.arange(64)
    x = np.exp(2j * np.pi * 3 * n / 64)
    y = fft_upsample(x, 4)
    assert np.allclose(y[::4], x, atol=1e-9)
    assert np.allclose(y[2], np.exp(2j * np.pi * 3 * 0.5 / 64), atol=1e-9)


def test_pipeline_gr_tempest_writes_measured_sync(tmp_path, make_cfg):
    src = tmp_path / "drift.cf32"
    write_iq(src, drifted_capture(300, 777).iq)
    p = Pipeline(make_cfg(src, **{"raster.method": "gr_tempest"}), log=quiet)
    p.run()
    sync = json.loads((stage_dir(p.run_dir, "raster") / "sync_meta.json").read_text())
    assert sync["method"] == "gr_tempest"
    assert sync["measured"]["period_ppm"] == pytest.approx(-300, abs=15)
    assert (stage_dir(p.run_dir, "stack") / "complex_ref.npy").is_file()


def test_capture_too_short_fails_loudly():
    res = drifted_capture(0, 0)
    with pytest.raises(RuntimeError, match="too short"):
        list(GrTempestRaster(cfg_for(), TINY_SAMPLE_RATE).run(res.iq[:2000]))


def test_import_deep_tempest_rg_png(tmp_path, make_cfg):
    from PIL import Image

    rng = np.random.default_rng(1)
    d = tmp_path / "dt"
    d.mkdir()
    for k in range(4):
        rgb = np.zeros((48, 64, 3), np.uint8)
        rgb[..., :2] = rng.integers(0, 256, (48, 64, 2))
        Image.fromarray(rgb).save(d / f"cap{k}.png")
    p = Pipeline(make_cfg(**{"run.stages": ["raster", "stack"], "raster.method": "import_frames",
                             "raster.frames_dir": str(d), "stack.n_frames": 4}), log=quiet)
    p.run()
    f = np.load(sorted(stage_dir(p.run_dir, "raster").glob("frame_*.npy"))[0])
    assert f.shape == (2, 48, 64) and abs(float(f.mean())) < 1e-6


def test_locks_through_strong_spurs_and_tracks_wander():
    """CW interferers and PSU-like hash beat with |IQ| and used to pull the lock by whole lines."""
    res = drifted_capture(150, 900, snr_db=3)
    n = np.arange(len(res.iq))
    rms = float(np.sqrt(np.mean(np.abs(res.iq) ** 2)))
    tones = sum(a * rms * np.exp(2j * np.pi * f * n / TINY_SAMPLE_RATE)
                for a, f in ((0.6, 3170.0), (0.4, -21400.0), (0.3, 8890.0)))
    g = GrTempestRaster(cfg_for(), TINY_SAMPLE_RATE)
    frames = [magnitude(f) for _, f in g.run((res.iq + tones).astype(np.complex64))]
    assert g.sync.period_ppm == pytest.approx(-150, abs=15)
    assert corr(np.mean(frames, 0), res.patterns[0]) > 0.6
