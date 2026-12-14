"""Restore stage: DRUNet inference on the stack output (minimal G1 path). Needs torch."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import quiet
from rephos.pipeline import Pipeline, stage_dir
from rephos.restore.preprocess import divide_by_max, joint_minmax_u8, prepare, remove_outliers

torch = pytest.importorskip("torch")

from rephos.restore.drunet import UNetRes, infer_layout, load_drunet  # noqa: E402

DT_PARAMS = 32_638_656  # Deep-TEMPEST's DRUNet (in_nc=2, out_nc=1, nc=64..512, nb=4, no bias)


def save_ckpt(path, in_nc=2, wrap=None, seed=0):
    torch.manual_seed(seed)
    m = UNetRes(in_nc=in_nc, out_nc=1, nc=(8, 16, 32, 64), nb=1)
    sd = m.state_dict()
    torch.save({wrap: sd} if wrap else sd, path)
    return path


def test_architecture_matches_deep_tempest_layout():
    m = UNetRes()
    assert sum(p.numel() for p in m.parameters()) == DT_PARAMS
    sd = m.state_dict()
    assert "m_down1.4.weight" in sd and "m_up1.0.weight" in sd and "m_head.bias" not in sd
    assert infer_layout(sd) == {"in_nc": 2, "out_nc": 1, "nc": (64, 128, 256, 512), "nb": 4,
                                "bias": False}
    y = m.eval()(torch.rand(1, 2, 37, 50))  # odd sizes are padded then cropped back
    assert y.shape == (1, 1, 37, 50)


@pytest.mark.parametrize("wrap", [None, "params", "state_dict"])
def test_load_checkpoint_variants(tmp_path, wrap):
    model, layout = load_drunet(save_ckpt(tmp_path / "m.pth", wrap=wrap))
    assert layout["nc"] == (8, 16, 32, 64) and layout["nb"] == 1 and not model.training


def test_preprocess_replicates_reference_quirk():
    u8 = np.array([[[10, 10, 10], [10, 5, 10], [10, 10, 40]]], np.uint8)
    # Centre pixel 5 < median 10: the uint8 wrap makes (5 - 10) = 251 > 20, so it is replaced.
    assert remove_outliers(u8, "deep_tempest")[0, 1, 1] == 10
    assert remove_outliers(u8, "symmetric")[0, 1, 1] == 5
    assert divide_by_max(np.array([[[0, 51]]], np.uint8)).tolist() == [[[0, 255]]]
    iq = np.stack([np.linspace(-1, 1, 12).reshape(3, 4), np.zeros((3, 4))])
    j = joint_minmax_u8(iq)
    assert j[0].min() == 0 and j[0].max() == 255 and np.all(j[1] == 127)  # shared scale
    x = prepare(iq, "deep_tempest")
    assert x.dtype == np.float32 and 0 <= x.min() and x.max() == 1.0


def test_tiled_matches_whole_frame_when_tile_covers_it(tmp_path):
    from rephos.restore.stage import run_model

    model, _ = load_drunet(save_ckpt(tmp_path / "m.pth"))
    x = np.random.default_rng(0).random((2, 48, 64)).astype(np.float32)
    whole = run_model(model, x, "cpu", False, None, 0)
    assert np.array_equal(whole, run_model(model, x, "cpu", False, 64, 8))
    tiled = run_model(model, x, "cpu", False, 32, 8)
    assert tiled.shape == whole.shape and np.isfinite(tiled).all()


def restore_cfg(make_cfg, ckpt, **ov):
    return make_cfg(**{"run.stages": ["capture", "raster", "stack", "restore"],
                       "restore.checkpoint": str(ckpt), **ov})


def test_pipeline_restore_end_to_end_and_cache(tmp_path, make_cfg):
    ckpt = save_ckpt(tmp_path / "m.pth")
    p = Pipeline(restore_cfg(make_cfg, ckpt), log=quiet)
    m1 = p.run()
    out = stage_dir(p.run_dir, "restore")
    img = np.load(out / "restored.npy")
    assert img.shape == (48, 64) and 0 <= img.min() and img.max() <= 1
    assert (out / "restored.png").is_file() and (out / "restore_input.png").is_file()
    meta = json.loads((out / "restore_meta.json").read_text())
    assert meta["input"] == "complex_ref" and meta["layout"]["in_nc"] == 2
    assert Pipeline(restore_cfg(make_cfg, ckpt), log=quiet).run()["stages"][-1]["status"] == "cached"
    # New weights at the same path invalidate the cache.
    save_ckpt(ckpt, seed=1)
    m2 = Pipeline(restore_cfg(make_cfg, ckpt), log=quiet).run()
    assert m2["stages"][-1]["status"] == "ran"
    assert m2["stages"][-1]["input_hashes"] != m1["stages"][-1]["input_hashes"]


def test_pipeline_restore_magnitude_model_uses_stack(tmp_path, make_cfg):
    ckpt = save_ckpt(tmp_path / "mag.pth", in_nc=1)
    p = Pipeline(restore_cfg(make_cfg, ckpt), log=quiet)
    p.run()
    meta = json.loads((stage_dir(p.run_dir, "restore") / "restore_meta.json").read_text())
    assert meta["input"] == "stacked"


def test_stacked_phase_ref_input(tmp_path, make_cfg):
    ckpt = save_ckpt(tmp_path / "m.pth")
    p = Pipeline(restore_cfg(make_cfg, ckpt, **{"restore.input": "stacked_phase_ref"}), log=quiet)
    p.run()
    assert (stage_dir(p.run_dir, "restore") / "restored.npy").is_file()


def test_clear_errors(tmp_path, make_cfg):
    with pytest.raises(FileNotFoundError, match="pretrained DRUNet"):
        Pipeline(restore_cfg(make_cfg, tmp_path / "missing.pth"), log=quiet).run()
    ckpt = save_ckpt(tmp_path / "m.pth")
    with pytest.raises(FileNotFoundError, match="raster.output=complex"):
        Pipeline(restore_cfg(make_cfg, ckpt, **{"raster.output": "magnitude",
                                                "run.name": "mag"}), log=quiet).run()
    with pytest.raises(ValueError, match="channels"):
        Pipeline(restore_cfg(make_cfg, ckpt, **{"restore.channels": 1, "run.name": "ch"}),
                 log=quiet).run()


def test_deep_tempest_png_through_restore(tmp_path, make_cfg):
    """No-radio G1 path: a deep-tempest RG capture PNG -> 1-frame stack -> DRUNet."""
    from PIL import Image

    d = tmp_path / "dt"
    d.mkdir()
    rgb = np.zeros((48, 64, 3), np.uint8)
    rgb[..., :2] = np.random.default_rng(2).integers(0, 256, (48, 64, 2))
    Image.fromarray(rgb).save(d / "capture1_image1.png")
    cfg = make_cfg(**{"run.stages": ["raster", "stack", "restore"],
                      "raster.method": "import_frames", "raster.frames_dir": str(d),
                      "stack.n_frames": 1, "restore.preprocess": "minmax",
                      "restore.checkpoint": str(save_ckpt(tmp_path / "m.pth"))})
    p = Pipeline(cfg, log=quiet)
    p.run()
    assert np.load(stage_dir(p.run_dir, "restore") / "restored.npy").shape == (48, 64)
