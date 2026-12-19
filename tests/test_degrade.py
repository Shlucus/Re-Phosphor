"""HDMI emanation forward model (TMDS + harmonic baseband) and the restore demo commands."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import quiet
from rephos.cli import main
from rephos.config import TargetConfig, load_config
from rephos.pipeline import Pipeline
from rephos.restore.degrade import (
    CTRL_TOKEN,
    EmanationParams,
    harmonic_baseband,
    simulate_capture,
    tmds_encode,
    tmds_frame,
)

pytest.importorskip("scipy")

SMALL = TargetConfig(resolution=(64, 48), refresh_hz=60, h_total=80, v_total=52)


def test_tmds_known_words_and_dc_balance():
    assert tmds_encode(np.array([[0x00]], np.uint8))[0, 0] == 0x100
    rng = np.random.default_rng(0)
    words = tmds_encode(rng.integers(0, 256, (4, 2000), dtype=np.uint8))
    assert words.max() < 1024
    ones = ((words[..., None] >> np.arange(10)) & 1).sum(-1)
    run = np.cumsum(2 * ones - 10, axis=1)  # running DC balance stays bounded per line
    assert np.abs(run).max() <= 20


def test_frame_has_control_tokens_in_blanking():
    w = tmds_frame(np.zeros((48, 64), np.uint8), SMALL)
    assert w.shape == (3, 52, 80) and np.all(w[:, 48:, :] == CTRL_TOKEN)
    z = harmonic_baseband(w, 3)
    assert z.shape == (52 * 80,) and np.iscomplexobj(z)


def test_simulated_capture_rasters_and_locks(tmp_path, make_cfg):
    from rephos.capture.synthetic import text_like_pattern

    img = (text_like_pattern(64, 48, 1, bg=1.0, fg=0.0) * 255).astype(np.uint8)
    iq = simulate_capture(img, SMALL, 12, EmanationParams(sample_rate_sps=1.2e6,
                                                          clock_ppm=200, snr_db=20))
    from rephos.io_utils import write_iq

    src = tmp_path / "sim.cf32"
    write_iq(src, iq)
    p = Pipeline(make_cfg(src, **{"raster.method": "gr_tempest", "capture.sample_rate_sps": 1.2e6,
                                  "stack.n_frames": 10}), log=quiet)
    p.run()
    sync = json.loads((p.run_dir / "01_raster" / "sync_meta.json").read_text())["measured"]
    assert sync["period_ppm"] == pytest.approx(-200, abs=10)
    assert sync["blanking_confidence"] > 3


def test_cli_simulate_and_demo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("run: {name: d, stages: [capture, raster, stack]}\n"
                   "capture: {backend: file_replay, source_path: s.cf32, sample_rate_sps: 1.2e6}\n"
                   "target: {resolution: [64, 48], h_total: 80, v_total: 52}\n"
                   "raster: {method: gr_tempest}\nstack: {n_frames: 6}\n")
    assert main(["simulate", "-c", str(cfg), "--frames", "8", "--snr-db", "20"]) == 0
    assert (tmp_path / "s.gt.png").is_file()
    assert main(["run", "-c", str(cfg)]) == 0
    assert main(["demo", "-c", str(cfg)]) == 0
    assert (tmp_path / "runs" / "d" / "demo.png").is_file()
    load_config(cfg)
