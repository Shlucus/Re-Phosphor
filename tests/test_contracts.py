"""Each stage honours its I/O contract + config / hook contracts."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from conftest import FILE_REPLAY, quiet
from rephos.capture.resolution import resolution_report
from rephos.config import Config, load_config
from rephos.io_utils import sha256_file
from rephos.pipeline import Pipeline, get_stage, stage_dir
from rephos.transcribe import RECONSTRUCTED_WATERMARK, SemanticResult, TextBox

SIDECAR_KEYS = {"stage", "version", "input_hashes", "params", "timing_s", "notes", "outputs"}


@pytest.fixture
def ran(make_cfg):
    cfg = make_cfg()
    p = Pipeline(cfg, log=quiet)
    manifest = p.run()
    return cfg, p, manifest


@pytest.mark.parametrize("stage", ["capture", "raster", "stack"])
def test_sidecar_contract(ran, stage):
    cfg, p, _ = ran
    d = stage_dir(p.run_dir, stage)
    meta = json.loads((d / f"{stage}_meta.json").read_text())
    assert SIDECAR_KEYS <= meta.keys()
    assert meta["stage"] == stage and meta["outputs"]
    for o in meta["outputs"]:
        assert sha256_file(d / o["path"]) == o["sha256"]


def test_inputs_chain_to_previous_outputs(ran):
    _, p, _ = ran
    prev = None
    for stage in ["capture", "raster", "stack"]:
        meta = json.loads((stage_dir(p.run_dir, stage) / f"{stage}_meta.json").read_text())
        if prev is not None:
            assert meta["input_hashes"] == [o["sha256"] for o in prev["outputs"]]
        prev = meta


def test_capture_chain_of_custody(ran, tiny_sample):
    cfg, p, _ = ran
    meta = json.loads((stage_dir(p.run_dir, "capture") / "capture_meta.json").read_text())
    assert meta["input_hashes"] == [sha256_file(tiny_sample)]
    assert meta["iq_sha256"] == sha256_file(stage_dir(p.run_dir, "capture") / "capture.cf32")
    assert "authorized" in meta["legal_notice"]


def test_raster_frames_and_sync(ran):
    cfg, p, _ = ran
    d = stage_dir(p.run_dir, "raster")
    sync = json.loads((d / "sync_meta.json").read_text())
    assert sync["representation"] == "complex_iq_2ch"
    frames = sorted(d.glob("frame_*_src*.npy"))
    assert len(frames) == sync["n_frames"] >= 30
    w, h = cfg.target.resolution
    assert np.load(frames[0]).shape == (2, h, w)
    assert all(f.with_suffix(".png").is_file() for f in frames)


def test_stack_outputs(ran):
    cfg, p, _ = ran
    d = stage_dir(p.run_dir, "stack")
    w, h = cfg.target.resolution
    assert np.load(d / "stacked.npy").shape == (h, w)
    assert np.load(d / "complex_ref.npy").shape == (2, h, w)  # complex carried to restore
    meta = json.loads((d / "stack_meta.json").read_text())
    for k in ["n_frames_used", "realized_latency_s", "align_method", "inter_frame_std_before",
              "inter_frame_std_after", "scene_resets"]:
        assert k in meta


def test_rerun_is_cached_and_force_reruns(ran):
    cfg, p, first = ran
    assert [s["status"] for s in first["stages"]] == ["ran"] * 3
    assert [s["status"] for s in p.run()["stages"]] == ["cached"] * 3
    assert [s["status"] for s in p.run(force=True)["stages"]] == ["ran"] * 3


def test_config_change_invalidates_downstream_only(make_cfg):
    Pipeline(make_cfg(), log=quiet).run()
    m = Pipeline(make_cfg(**{"stack.n_frames": 20}), log=quiet).run()
    assert [s["status"] for s in m["stages"]] == ["cached", "cached", "ran"]


def test_manifest(ran):
    _, p, manifest = ran
    on_disk = json.loads((p.run_dir / "run_manifest.json").read_text())
    for k in ["git_sha", "seed", "config_sha256", "code_sha256", "deterministic", "stages"]:
        assert k in on_disk
    assert on_disk["deterministic"] is True
    assert (p.run_dir / "config.snapshot.yaml").is_file()


def test_single_stage_needs_previous(make_cfg):
    with pytest.raises(FileNotFoundError):
        Pipeline(make_cfg(), log=quiet).run(stages=["stack"])


def test_config_rejects_typos_and_bad_order():
    with pytest.raises(ValidationError):
        Config.model_validate({"stack": {"n_frame": 10}})
    with pytest.raises(ValidationError):
        Config.model_validate({"run": {"stages": ["stack", "capture"]}})


@pytest.mark.parametrize("name", ["default", "file_replay", "poc_rtlsdr_480p", "hackrf_1080p",
                                  "deep_tempest_dataset", "demo_restore"])
def test_shipped_configs_validate(name):
    load_config(FILE_REPLAY.parent / f"{name}.yaml")


def test_replay_auto_frames_warns_nondeterministic(make_cfg):
    cfg = make_cfg(**{"stack.n_frames": "auto"})
    assert not cfg.deterministic
    assert any("NOT reproducible" in w for w in cfg.warnings())


@pytest.mark.parametrize("name", ["classify", "colorize", "upscale", "report",
                                  "transcribe"])
def test_later_stages_not_built(name):
    with pytest.raises(NotImplementedError):
        get_stage(name)


def test_resolution_math_tiers():
    hack = load_config(FILE_REPLAY.parent / "hackrf_1080p.yaml")
    r = resolution_report(hack)
    assert r.px_per_element == pytest.approx(7.425, rel=1e-3)  # ~7.4 px
    assert r.center_freq_hz == pytest.approx(445.5e6)
    assert any("NOT recoverable" in w for w in r.warnings)
    rtl = hack.model_copy(update={"capture": hack.capture.model_copy(
        update={"sample_rate_sps": 2.4e6})})
    assert resolution_report(rtl).px_per_element == pytest.approx(61.9, rel=1e-2)  # ~62 px


def test_semantic_hook_guardrail():
    ok = TextBox(box=(0, 0, 10, 5), text="pw", char_confidences=[0.9, 0.2])
    assert SemanticResult(boxes=[ok]).watermark == RECONSTRUCTED_WATERMARK
    with pytest.raises(ValidationError):
        TextBox(box=(0, 0, 10, 5), text="pw", char_confidences=[0.9])
