"""Colour physics sim (4-lane TMDS), colour metrics, coherent stacking and the colour map."""

from __future__ import annotations

import numpy as np
import pytest

from rephos.colorize.colourmap import AmplitudeLUT, VibranceMap, tile_means
from rephos.colorize.forward import GREYS, Calibration, calibration_card, lane_basis, ui_screen
from rephos.colorize.palette import ciede2000, delta_e, srgb_to_lab
from rephos.colorize.stack import blanking_reference, coherent_stack
from rephos.config import TargetConfig
from rephos.restore.degrade import (
    CTRL_TOKENS,
    GUARD_BAND,
    LaneModel,
    Timing,
    clock_symbol,
    emanation,
    harmonic_baseband,
    tmds_encode,
    tmds_frame,
)

SMALL = TargetConfig(resolution=(64, 48), refresh_hz=60, h_total=80, v_total=52)


def _tmds_reference(line: np.ndarray) -> list[int]:
    """Scalar DVI 1.0 encoder, straight from the spec flowchart."""
    out, cnt = [], 0
    for d in line.tolist():
        b = [(d >> i) & 1 for i in range(8)]
        n1 = sum(b)
        xnor = n1 > 4 or (n1 == 4 and b[0] == 0)
        q = [b[0]]
        for i in range(1, 8):
            q.append(1 - (q[-1] ^ b[i]) if xnor else q[-1] ^ b[i])
        q.append(0 if xnor else 1)
        ones = sum(q[:8])
        zeros = 8 - ones
        if cnt == 0 or ones == zeros:
            inv = q[8] == 0
            word = q[:8] if not inv else [1 - v for v in q[:8]]
            word = word + [q[8], 1 - q[8]]
            cnt += (zeros - ones) if inv else (ones - zeros)
        elif (cnt > 0 and ones > zeros) or (cnt < 0 and zeros > ones):
            word = [1 - v for v in q[:8]] + [q[8], 1]
            cnt += 2 * q[8] + (zeros - ones)
        else:
            word = q[:8] + [q[8], 0]
            cnt += -2 * (1 - q[8]) + (ones - zeros)
        out.append(sum(v << i for i, v in enumerate(word)))
    return out


def test_table_encoder_matches_spec_reference():
    rng = np.random.default_rng(0)
    lines = rng.integers(0, 256, (6, 300), dtype=np.uint8)
    lines[3, 50:250] = 0xC4  # a uniform run: DC-balance cycling
    got = tmds_encode(lines)
    for row, ref in zip(got, lines, strict=True):
        assert row.tolist() == _tmds_reference(ref)


def test_control_periods_sync_and_guard_band():
    w = tmds_frame(np.zeros((48, 64, 3), np.uint8), SMALL, Timing())
    assert set(np.unique(w[2, 48:, :-2])) <= set(CTRL_TOKENS.tolist())  # blue: HSYNC/VSYNC
    assert len(np.unique(w[2, :, 64:70])) > 1  # hsync pulse present in h-blanking
    assert np.all(w[:, :47, -2:] == GUARD_BAND[:, None, None])  # HDMI guard band
    assert np.all(w[0, 48:, :-2] == CTRL_TOKENS[0])  # red lane: plain control token


def test_lane_model_and_clock_pair():
    img = np.random.default_rng(1).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    words = tmds_frame(img, SMALL)
    eq = emanation(words, (3,), LaneModel.equal())[0]
    assert np.allclose(eq, harmonic_baseband(words, 3), atol=1e-4)
    assert abs(clock_symbol(4)) < 1e-9 and abs(clock_symbol(3)) > 1  # square wave: odd only
    lanes = LaneModel.random(np.random.default_rng(0), (3, 4))
    z = emanation(words, (3, 4), lanes)
    assert z.shape == (2, 52 * 80) and not np.allclose(z[0], eq)


def _within_grey(ks, lanes, n=600, tol=0.1, mag=False):
    rng = np.random.default_rng(0)
    cols = rng.integers(0, 256, (n, 3)).astype(np.uint8)
    cols = cols[(cols.max(1) - cols.min(1)) >= 8]
    cal = Calibration.from_lanes(lanes, ks)
    f, g = cal.predict(cols), cal.locus()
    if mag:
        f, g = np.abs(f), np.abs(g)
    scale = np.sqrt(np.mean(np.sum(np.abs(g) ** 2, 1)))
    d = np.sqrt((np.abs(f[:, None] - g[None]) ** 2).sum(-1)).min(1) / scale
    return float(np.mean(d < tol))


def test_separability_needs_two_harmonics():
    """The colour physics result: |IQ| and one harmonic hide most colours, two do not."""
    eq = LaneModel.equal()
    assert _within_grey((3,), eq, mag=True) > 0.9
    assert _within_grey((3,), eq) > 0.6
    assert _within_grey((1, 2), eq) < 0.2
    rnd = LaneModel.random(np.random.default_rng(3), (3, 4))
    assert _within_grey((3, 4), rnd) < 0.15


def test_ciede2000_reference_pairs():
    # Sharma, Wu, Dalal (2005) test data, pairs 1, 7 and 17.
    lab1 = np.array([[50, 2.6772, -79.7751], [50, 0, 0], [50, 2.5, 0]])
    lab2 = np.array([[50, 0, -82.7485], [50, -1, 2], [73, 25, -18]])
    assert ciede2000(lab1, lab2) == pytest.approx([2.0425, 2.3669, 27.1492], abs=1e-3)
    assert srgb_to_lab(np.array([255, 255, 255]))[0] == pytest.approx(100, abs=1e-3)
    assert delta_e(np.array([10, 20, 30]), np.array([10, 20, 30])) == pytest.approx(0)


def test_coherent_stack_removes_frame_phase_and_ramp():
    rng = np.random.default_rng(0)
    truth = (rng.standard_normal((40, 30)) + 1j * rng.standard_normal((40, 30))).astype(
        np.complex64)
    vt, step = 50, 0.9  # residual carrier: 0.9 rad per frame, ramped down each frame
    ramp = np.exp(1j * step * np.arange(40)[:, None] / vt)
    frames = []
    for k in range(60):
        noise = 0.5 * (rng.standard_normal(truth.shape) + 1j * rng.standard_normal(truth.shape))
        frames.append(truth * ramp * np.exp(1j * (k * step + rng.normal(0, 0.2))) + noise)
    st, info = coherent_stack(frames, block=20, rows_per_frame=vt)
    corr = abs(np.vdot(truth, st)) / np.linalg.norm(truth) / np.linalg.norm(st)
    assert corr > 0.97 and info["blocks"] == 3
    assert info["frame_step_rad"] == pytest.approx(step, abs=0.1)
    rough, _ = coherent_stack(frames, block=20)  # without the de-ramp
    assert abs(np.vdot(truth, rough)) < abs(np.vdot(truth, st))


def test_blanking_reference_and_tiles():
    z = np.full((52, 80), 2 + 1j, np.complex64)
    z[:48, :64] = 7
    assert blanking_reference(z, 64, 48) == pytest.approx(2 + 1j)
    assert tile_means(np.arange(16.0).reshape(4, 4), 2).tolist() == [[2.5, 4.5], [10.5, 12.5]]


def test_calibration_fit_recovers_lanes_and_map_flags_colour():
    ks = (3, 4)
    lanes = LaneModel.random(np.random.default_rng(5), ks)
    _, _, rgb = calibration_card(640, 480, seed=1)
    truth = Calibration.from_lanes(lanes, ks)
    y = truth.predict(rgb) * np.exp(0.3j)  # unknown common phase is absorbed in the fit
    cal = Calibration.fit(y, rgb, ks)
    assert cal.residual < 1e-6
    vm = VibranceMap(cal)
    probe = np.array([[245, 245, 245], [30, 30, 30], [255, 0, 0], [0, 120, 215]], np.uint8)
    out = vm(cal.predict(probe))
    assert out["vibrance"][:2].max() < 1e-6 and out["vibrance"][2:].min() > 0.05
    assert np.all(out["rgb"][:2] == probe[:2])


def test_amplitude_lut_classifies_bands():
    rgb = np.array([v for v in GREYS[[0, 128, 255]]] + [[255, 0, 0]], np.uint8)
    lut = AmplitudeLUT.fit(np.array([0.1, 0.5, 0.9, 0.7]), rgb)
    cls_, colour = lut.predict(np.array([0.12, 0.68, 0.88]))
    assert [lut.names[i] for i in cls_] == ["black", "red", "white"]
    assert colour.tolist() == [False, True, False]


def test_screens_and_basis_cache():
    img, lines = ui_screen(320, 240, seed=2, with_text=True)
    assert img.shape == (240, 320, 3) and lines and {"box", "text", "tier"} <= set(lines[0])
    b1 = lane_basis(GREYS, (3, 4))
    b1[:] = 0  # callers get a copy: the cache cannot be corrupted
    assert np.abs(lane_basis(GREYS, (3, 4))).max() > 0


def test_colour_sim_end_to_end_small():
    pytest.importorskip("scipy")
    from rephos.colorize.evaluate import ColourSimSpec, run_colour_sim

    spec = ColourSimSpec(resolution=(160, 120), h_total=200, v_total=132, sample_rate_sps=2e6,
                         n_frames=12, block=6, snr_db=20, tile=8, adc_bits=None,
                         phase_noise=0.0)
    r = run_colour_sim(spec, log=lambda *_: None)
    assert r["calibration_residual"] < 0.15
    for key in ("cm0_lut", "cm2_one_harmonic", "cm2_map"):
        assert 0 <= r[key]["lane_f1"] <= 1 and "de_median" in r[key]
    assert r["cm2_map"]["de_median"] <= r["cm0_lut"]["de_median"]


def test_hint_sample_and_zero_init_head():
    torch = pytest.importorskip("torch")
    from rephos.restore.colour_hint import HintSimSpec, make_sample
    from rephos.restore.drunet import UNetRes
    from rephos.restore.train import add_input_channels, levenshtein

    s = make_sample(HintSimSpec(resolution=(160, 120), h_total=200, v_total=132), seed=1)
    assert s["x"].shape == (3, 120, 160) and s["y"].shape == (1, 120, 160)
    assert 0 <= s["x"][2].min() and s["x"][2].max() <= 1
    m = UNetRes(in_nc=2, nc=(8, 16, 32, 64), nb=1).eval()
    x = torch.rand(1, 2, 32, 32)
    before = m(x)
    add_input_channels(m, 1)
    after = m(torch.cat([x, torch.rand(1, 1, 32, 32)], 1))
    assert m.in_nc == 3 and torch.allclose(before, after, atol=1e-6)
    assert levenshtein("kitten", "sitting") == 3
