"""Full no-radio pipeline on the tiny synthetic capture (Phase A exit) + stack behaviour."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import quiet
from rephos.capture.file_replay_backend import FileReplayBackend
from rephos.capture.synthetic import TINY_FRAMES
from rephos.cli import main
from rephos.config import CaptureConfig
from rephos.io_utils import magnitude, sha256_file
from rephos.pipeline import Pipeline, stage_dir
from rephos.stack.align import apply_shift, estimate_shift
from rephos.stack.combine import Welford, sigma_clip_mean


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def test_end_to_end_stack_beats_single_frame(make_cfg, tiny_sample):
    """G2 groundwork: stacked frame is measurably cleaner than one frame."""
    p = Pipeline(make_cfg(), log=quiet)
    p.run()
    gt = np.load(tiny_sample.with_suffix(".gt.npy"))[0]
    stacked = np.load(stage_dir(p.run_dir, "stack") / "stacked.npy")
    single = magnitude(np.load(sorted(stage_dir(p.run_dir, "raster").glob("*.npy"))[0]))
    assert corr(stacked, gt) > corr(single, gt) + 0.1
    meta = json.loads((stage_dir(p.run_dir, "stack") / "stack_meta.json").read_text())
    assert meta["inter_frame_std_after"] < meta["inter_frame_std_before"] / 3
    assert meta["n_frames_used"] == 30 and meta["scene_resets"] == 0


def test_deterministic_across_run_dirs(tmp_path, make_cfg):
    a = Pipeline(make_cfg(**{"run.runs_dir": str(tmp_path / "a")}), log=quiet)
    b = Pipeline(make_cfg(**{"run.runs_dir": str(tmp_path / "b")}), log=quiet)
    a.run(), b.run()
    fa, fb = (stage_dir(x.run_dir, "stack") / "stacked.npy" for x in (a, b))
    assert sha256_file(fa) == sha256_file(fb)


def test_scene_change_splits_stack(make_cfg, scene_sample):
    p = Pipeline(make_cfg(scene_sample), log=quiet)
    p.run()
    meta = json.loads((stage_dir(p.run_dir, "stack") / "stack_meta.json").read_text())
    assert meta["scene_resets"] == 1
    assert meta["segments"][1]["src_frames"][0] == 15
    assert (stage_dir(p.run_dir, "stack") / "seg_00.npy").is_file()


def test_no_scene_reset_when_disabled(make_cfg, scene_sample):
    p = Pipeline(make_cfg(scene_sample, **{"stack.scene_change_reset": False}), log=quiet)
    p.run()
    meta = json.loads((stage_dir(p.run_dir, "stack") / "stack_meta.json").read_text())
    assert meta["scene_resets"] == 0


def test_budget_mode_stops_on_clock_and_is_not_cached(make_cfg):
    ticks = iter(np.arange(0, 100, 0.1))  # 0.1 s per clock read
    cfg = make_cfg(**{"stack.n_frames": "auto", "stack.latency_budget_s": 1.0,
                      "stack.early_stop": False})
    p = Pipeline(cfg, clock=lambda: float(next(ticks)), log=quiet)
    p.run()
    meta = json.loads((stage_dir(p.run_dir, "stack") / "stack_meta.json").read_text())
    assert meta["mode"] == "budget" and meta["stop_reason"] == "latency_budget"
    assert meta["n_frames_consumed"] < TINY_FRAMES
    assert meta["cache_key"] is None and meta["deterministic"] is False


def test_import_frames_passthrough(tmp_path, make_cfg):
    src = Pipeline(make_cfg(), log=quiet)
    src.run()
    m = Pipeline(make_cfg(**{"run.stages": ["raster", "stack"], "raster.method": "import_frames",
                             "raster.frames_dir": str(stage_dir(src.run_dir, "raster")),
                             "run.name": "imported"}), log=quiet).run()
    assert [s["status"] for s in m["stages"]] == ["ran", "ran"]


def test_file_replay_backend_chunks_and_duration(tiny_sample):
    cfg = CaptureConfig(source_path=tiny_sample, sample_rate_sps=100e3, chunk_samples=1000)
    be = FileReplayBackend()
    be.open(str(tiny_sample), cfg)
    blocks = list(be.stream_iq())
    assert all(b.dtype == np.complex64 for b in blocks)
    assert sum(b.size for b in blocks) == be.info.extra["n_samples"]
    be.close()


def test_capture_duration_limit(make_cfg):
    p = Pipeline(make_cfg(**{"capture.duration_s": 0.1}), log=quiet)
    p.run(stages=["capture"])
    meta = json.loads((stage_dir(p.run_dir, "capture") / "capture_meta.json").read_text())
    assert meta["n_samples"] == 10_000


def test_missing_source_is_a_clear_error(make_cfg, tmp_path):
    with pytest.raises(FileNotFoundError, match="make-sample"):
        Pipeline(make_cfg(tmp_path / "nope.cf32"), log=quiet).run()


@pytest.mark.parametrize("method,tol", [("ecc", 0.1), ("fft_xcorr", 0.3)])
def test_align_recovers_known_shift(method, tol):
    import cv2

    from rephos.capture.synthetic import text_like_pattern

    ref = cv2.GaussianBlur(text_like_pattern(64, 48, seed=1), (0, 0), 1.0)
    moved = apply_shift(ref, -1.5, 0.75)  # moved(x + 1.5, y - 0.75) == ref(x, y)
    dx, dy, used = estimate_shift(ref, moved, method)
    assert used == method
    assert abs(dx - 1.5) < tol and abs(dy + 0.75) < tol


def test_welford_and_sigma_clip():
    rng = np.random.default_rng(0)
    xs = [rng.normal(1.0, 0.1, (8, 8)) for _ in range(20)]
    xs[5] = xs[5] + 50.0  # outlier frame (glitch / interference burst)
    w = Welford((8, 8))
    for x in xs:
        w.update(x)
    np.testing.assert_allclose(w.mean, np.mean(xs, 0))
    np.testing.assert_allclose(w.var, np.var(xs, 0, ddof=1))
    clipped, rej = sigma_clip_mean(xs, w.mean, w.var, k=2.0)
    assert abs(clipped.mean() - 1.0) < 0.05 < abs(w.mean.mean() - 1.0)
    assert rej > 0


def test_cli_run_and_info(tmp_path, tiny_sample, capsys):
    from conftest import FILE_REPLAY

    sets = ["--set", f"capture.source_path={tiny_sample}", "--set",
            f"run.runs_dir={tmp_path / 'runs'}"]
    assert main(["run", "-c", str(FILE_REPLAY), *sets]) == 0
    assert main(["info", "-c", str(FILE_REPLAY.parent / "hackrf_1080p.yaml")]) == 0
    out = capsys.readouterr().out
    assert "px / element" in out and "authorized" in out


def test_cu8_replay_matches_cf32(tmp_path, make_cfg, tiny_sample):
    """rtl_sdr .cu8 captures replay directly and raster like the float original."""
    iq = np.fromfile(tiny_sample, np.complex64)
    scale = 100.0 / np.abs(iq).max()
    u8 = np.empty(iq.size * 2, np.uint8)
    u8[0::2] = np.clip(np.round(iq.real * scale + 127.5), 0, 255)
    u8[1::2] = np.clip(np.round(iq.imag * scale + 127.5), 0, 255)
    cu8 = tmp_path / "cap.cu8"
    u8.tofile(cu8)
    p = Pipeline(make_cfg(cu8), log=quiet)
    p.run()
    st = np.load(stage_dir(p.run_dir, "stack") / "stacked.npy")
    gt = np.load(tiny_sample.with_suffix(".gt.npy"))[0]
    assert corr(st, gt) > 0.75


def test_pending_frames_not_dropped_at_end(make_cfg, scene_sample):
    """A frame held as a possible scene change at the end of input is kept, not lost."""
    p = Pipeline(make_cfg(scene_sample, **{"stack.n_frames": 16}), log=quiet)
    p.run()
    meta = json.loads((stage_dir(p.run_dir, "stack") / "stack_meta.json").read_text())
    assert meta["n_frames_consumed"] == 16
    assert sum(s["n_frames"] for s in meta["segments"]) == 16
