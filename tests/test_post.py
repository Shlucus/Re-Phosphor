"""Post-processing: the switches, slice joining from start to end, and what the live view does with
them."""

from __future__ import annotations

import time

import numpy as np
import pytest
from scipy.signal import firwin, lfilter

from rephos.live import clear, join, options, post
from rephos.live.radio import Radio
from rephos.live.run import LiveConfig, run_clear

# a small screen, so that a whole round of joining takes a few seconds of simulated signal
FS, HT, VT, W, HG, H = 100e3, 80, 50, 64, 40, 1000
PCLK = HT * VT * 60.0 * (1 - 3e-6)
CENTRE = H * PCLK + 20e3
UP = 4                                   # the leak is made this much wider than the radio hears


@pytest.fixture(autouse=True)
def joins_by_itself(monkeypatch):
    """The radio in here is a fast one, so that joining is quick to test."""
    monkeypatch.setattr(post, "WIDE_SPS", 1e9)


def page() -> np.ndarray:
    s = np.zeros((HG, W))
    s[5:35:4, 4:60] = 1                  # lines across
    s[8:30, 10:12] = 1                   # bars 2, 1 and 3 pixels wide: finer than one sample
    s[8:30, 20:21] = 1
    s[8:30, 30:33] = 1
    return s


class Wide(Radio):
    """The leak of `page` around the H-th multiple of the pixel clock, as a radio tuned anywhere
    near it hears it: one stream, which hop() moves without a break."""

    realtime = False

    def __init__(self, can_hop: bool = True, noise: float = 0.35) -> None:
        super().__init__(FS)
        self.can_hop, self.noise = can_hop, noise
        self.t, self.hops, self.zi = 0, [], np.zeros(94, complex)
        self.taps = firwin(95, 0.84 / UP)
        self.rng = np.random.default_rng(1)

    def tune(self, freq_hz: float, gain_db: float) -> None:
        self.freq_hz, self.gain_db = float(freq_hz), float(gain_db)

    def hop(self, freq_hz: float) -> float:
        self.freq_hz = float(freq_hz)
        self.hops.append(self.freq_hz)
        return 0.0

    def page_at(self, t: int) -> np.ndarray:
        return page()

    def chunks(self, nbytes: int):
        n = nbytes // 2
        while True:
            img = self.page_at(self.t)
            t = (np.arange(n * UP) + self.t * UP) / (FS * UP)
            self.t += n
            y, x = np.divmod(((t * PCLK + 77.7) % (HT * VT)).astype(np.int64), HT)
            a = np.full(len(t), 0.3 + 0.2j)
            on = (x < W) & (y < HG)
            a[on] = np.where(img[y[on], x[on]] > 0, 1.0 - 0.4j, 0.35 + 0.15j)
            z, self.zi = lfilter(self.taps, 1, a * np.exp(2j * np.pi * (((H * PCLK - self.freq_hz) * t)
                                                                         % 1)), zi=self.zi)
            out = z[::UP] + self.noise * (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n))
            v = np.empty(2 * n, np.float32)
            v[0::2], v[1::2] = out.real, out.imag
            yield np.clip(np.round(v * 30 + 127.5), 0, 255).astype(np.uint8).tobytes()


class Keep:
    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []

    def show(self, g: np.ndarray) -> bool:
        self.frames.append(g)
        return True


STEP = float(options.SETTING["join_step"].start)   # slice spacing as it starts
CFG = LiveConfig(rate_sps=FS, pixel_clock_hz=HT * VT * 60.0, width=W, height=HG, h_total=HT, v_total=VT)


def fine_bars(g: np.ndarray) -> float:
    """How alike the thin bars in the picture g are to those on the page, pixel by pixel; the best
    of a few pixels of shift, since where the picture starts across is not what is tested here."""
    x = np.minimum((np.arange(W) * g.shape[1] / W).astype(np.int64), g.shape[1] - 1)
    seen = g[10:28][:, x].astype(float).mean(0)
    want = page()[10:28].mean(0)[6:36]
    return max(float(np.corrcoef(np.roll(seen, k)[6:36], want)[0, 1]) for k in range(-4, 5))


def test_options_start_as_said_and_are_remembered(tmp_path) -> None:
    o = options.Options(tmp_path / "o")
    assert (o.join, o.follow, o.foldnet) == (True, True, False)
    o.set("join", False)
    assert options.Options(tmp_path / "o").join is False
    (tmp_path / "bad").write_text("not json")
    assert options.Options(tmp_path / "bad").join is True
    for o in options.OPTIONS:                   # what the sidebar shows
        assert o.pros and o.cons and o.name


def test_foldnet_says_what_is_missing(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("REPHOS_FOLDNET", raising=False)
    assert options.foldnet_missing()
    (tmp_path / "rephos").mkdir()
    (tmp_path / "rephos" / "foldnet.npz").write_bytes(b"x")
    assert options.foldnet_model() == tmp_path / "rephos" / "foldnet.npz"
    assert not options.foldnet_missing()


class Stub:
    can_hop = True

    def __init__(self) -> None:
        self.freq_hz, self.hops = 100e6, []

    def hop(self, f: float) -> float:
        self.freq_hz = f
        self.hops.append(f)
        return 0.0


def test_hopper_listens_below_and_above_then_comes_back() -> None:
    radio, piece = Stub(), bytes(2 * 1000)
    h = join.Hopper(radio, 100e6, 10e3, listen_s=0.3, settle_s=0.1, back_s=0.1)
    assert h.route(piece, 0)                    # nothing asked for: all of it is the picture's
    h.begin()
    mine = [h.route(piece, 1000 * (i + 1)) for i in range(20)]
    assert radio.hops == [100e6 - 4e3, 100e6 + 4e3, 100e6]
    assert mine[:3] == [True] * 3 and not any(mine[3:12]) and all(mine[12:])
    assert [s.freq_hz for s in h.slices] == [100e6, 100e6 - 4e3, 100e6 + 4e3]
    assert [len(s.x) for s in h.slices] == [3000] * 3
    assert h.slices[1].at - h.slices[0].at == 4000          # 3000 heard, 1000 settling


def test_more_slices_on_each_side_as_far_as_the_screen_is_heard() -> None:
    radio, piece = Stub(), bytes(2 * 1000)
    h = join.Hopper(radio, 100e6, 10e3, listen_s=0.3, settle_s=0.1, back_s=0.1, side=2)
    h.begin()
    for i in range(30):
        h.route(piece, 1000 * i)
    assert radio.hops == [100e6 - 4e3, 100e6 + 4e3, 100e6 - 8e3, 100e6 + 8e3, 100e6]
    none = np.empty(0)
    heard = [join.Spectrum(none, none, none, none, none, none, agree=a)
             for a in (0.9, 0.01, 0.5, 0.6, 0.3)]
    assert [s.agree for s in join.usable(heard, 0.1)] == [0.9, 0.5, 0.3]    # nothing past the silent one


def test_hopper_gives_up_a_round_with_lost_samples_and_on_stop() -> None:
    radio, piece = Stub(), bytes(2 * 1000)
    h = join.Hopper(radio, 100e6, 10e3, listen_s=0.3, settle_s=0.1)
    h.begin()
    for i in range(4):
        h.route(piece, 1000 * i)                # centre heard, now below
    h.route(piece, 9000, gap=500)
    while h.busy:
        h.route(piece, 0)
    assert radio.freq_hz == 100e6 and h.slices is None
    h.begin()
    h.route(piece, 0)
    h.stop()
    h.route(piece, 0)
    assert not h.busy and h.slices is None
    h.begin()
    for i in range(4):
        h.route(piece, 1000 * i)
    h.finish()                                  # the live view ends: back to where it was tuned
    assert radio.freq_hz == 100e6


def test_blend_puts_the_joined_frame_onto_the_live_one() -> None:
    rng = np.random.default_rng(3)
    rows, cl, cj = 20, 16, 64
    nl, nj = rows * cl, rows * cj
    lines = np.fft.fftfreq(nj, 1 / nj)
    T = np.fft.fft(rng.standard_normal(nj) + 1j * rng.standard_normal(nj))
    T[np.abs(lines) > 0.9 * cj / cl * nl / 2] = 0          # what the slices can hear at most
    truth = np.fft.ifft(T).reshape(rows, cj)
    low = T[(lines >= -nl / 2) & (lines < nl / 2)]           # the same lines, fewer of them
    live = (np.fft.ifft(low) * (nl / nj) * np.exp(0.4j)).reshape(rows, cl)
    n = np.arange(nj)
    joined = 2 * np.exp(1j) * np.roll(truth.ravel(), 37) * np.exp(2j * np.pi * 5 * n / nj)
    b = join.Blend()
    b.ROWS = 0.5                    # noise-like detail down the page too: keep all of it here
    assert b.add(joined.reshape(rows, cj), live) > 0.99
    out = b.picture(live)
    assert out.shape == (rows, cj)
    assert np.corrcoef(np.abs(out).ravel(), np.abs(truth).ravel())[0, 1] > 0.99
    assert b.add(np.roll(joined, 3).reshape(rows, cj), live) > 0.99 and b.rounds == 2
    assert join.Blend().add(rng.standard_normal((rows, cj)) + 0j, live) is None


class Bar:
    """What run_clear reads of the sidebar."""
    look = None

    def __init__(self, **settings) -> None:
        self.options = options.Options(remember=False)
        for k, v in settings.items():
            self.options.set(k, v)
        self.said: list[str] = []

    def say(self, text):
        self.said.append(text)

    answer = say

    def joining(self, text):
        self.shown = text
        self.seen = [*getattr(self, "seen", []), text][-500:]

    def status(self, s):
        pass


def framed(bar: Bar):
    w = Keep()
    w.sidebar = bar
    return w


def test_joined_picture_has_finer_detail_than_the_live_one() -> None:
    radio = Wide(can_hop=False)
    radio.tune(CENTRE, 0.0)
    plain = Keep()
    run_clear(CFG, radio, [plain], CENTRE, max_seconds=40.0, log=lambda m: None)
    radio = Wide()
    radio.tune(CENTRE, 0.0)
    # the simulated leak fades fast beside the band: slices nearer to it stay clean enough here
    joined = framed(Bar(join_mode="Automatic", join_step=0.4))
    run_clear(CFG, radio, [joined], CENTRE, max_seconds=40.0, log=lambda m: None)
    assert radio.hops[:3] == [CENTRE - 0.4 * FS, CENTRE + 0.4 * FS, CENTRE]
    assert radio.freq_hz == CENTRE
    wide = [g for g in joined.frames if g.shape[1] > plain.frames[-1].shape[1]]
    assert len(wide) > 10
    assert fine_bars(wide[-1]) > fine_bars(plain.frames[-1]) + 0.1


def test_joining_works_in_the_phase_view_too() -> None:
    class Look:
        phase = True

    bar = Bar(join_rounds=1, join_listen_s=2.0)
    bar.look = Look()
    bar.options.ask("join")
    radio = Wide()
    radio.tune(CENTRE, 0.0)
    w = framed(bar)
    run_clear(CFG, radio, [w], CENTRE, max_seconds=30.0, log=lambda m: None)
    assert not any("turn on" in t for t in bar.said)
    assert radio.hops == [CENTRE - STEP * FS, CENTRE + STEP * FS, CENTRE]


def test_five_slices_join_too(monkeypatch) -> None:
    monkeypatch.setattr(post, "FAR", 1.0)             # a small page here: hardly wider than the radio
    bar = Bar(join_mode="Automatic", join_step=0.3, join_side=2, join_rounds=1)
    radio = Wide()
    radio.tune(CENTRE, 0.0)
    w = framed(bar)
    run_clear(CFG, radio, [w], CENTRE, max_seconds=35.0, log=lambda m: None)
    assert radio.hops == [CENTRE + k * 0.3 * FS for k in (-1, 1, -2, 2)] + [CENTRE]
    assert any("1 pass joined" in t for t in bar.said)


def test_manual_joining_waits_for_join_now_and_follows_the_settings() -> None:
    bar = Bar()                                       # Manual, as it starts
    radio = Wide()
    radio.tune(CENTRE, 0.0)
    run_clear(CFG, radio, [framed(bar)], CENTRE, max_seconds=20.0, log=lambda m: None)
    assert radio.hops == []                           # nobody pressed Join now
    bar = Bar(join_rounds=2, join_step=0.3, join_listen_s=2.0)
    bar.options.ask("join")                           # pressed before the page stood still
    radio = Wide()
    radio.tune(CENTRE, 0.0)
    run_clear(CFG, radio, [framed(bar)], CENTRE, max_seconds=40.0, log=lambda m: None)
    assert radio.hops == [CENTRE - 0.3 * FS, CENTRE + 0.3 * FS, CENTRE] * 2   # 2 rounds, no more
    assert any("pass 2 of 2" in t for t in bar.said)
    assert bar.shown == "Join more"                   # on the Join now button
    assert any(t.startswith("Starts in") for t in bar.seen)
    assert "Joining 2 of 2" in bar.seen


def test_a_fast_radio_joins_only_when_asked(monkeypatch) -> None:
    monkeypatch.setattr(post, "WIDE_SPS", CFG.rate_sps)
    radio = Wide()
    radio.tune(CENTRE, 0.0)
    run_clear(CFG, radio, [framed(Bar(join_mode="Automatic", join_step=0.4))], CENTRE, max_seconds=15.0,
              log=lambda m: None)
    assert not radio.hops


def test_a_noisy_pass_is_skipped_and_the_live_picture_kept(monkeypatch) -> None:
    monkeypatch.setattr(post, "AGREE", 1.01)          # no pass is ever clean enough
    bar = Bar(join_rounds=2, join_listen_s=2.0)
    bar.options.ask("join")
    radio = Wide()
    radio.tune(CENTRE, 0.0)
    w = framed(bar)
    run_clear(CFG, radio, [w], CENTRE, max_seconds=40.0, log=lambda m: None)
    assert len(radio.hops) == 6
    assert sum("too noisy" in t for t in bar.said) == 2
    assert bar.shown == "Join more"
    assert all(g.shape == w.frames[0].shape for g in w.frames)


class Lossy(Wide):
    """Loses samples without a word each time it comes back to the tuned frequency, as an RTL-SDR
    often does after a retune: here 300, which is not a whole number of lines."""

    def hop(self, freq_hz: float) -> float:
        if freq_hz == CENTRE:
            self.t += 300
        return super().hop(freq_hz)


def test_samples_lost_on_the_way_back_are_not_taken_for_a_new_page() -> None:
    bar = Bar(join_mode="Automatic", join_between_s=0, join_rounds=4, join_listen_s=2.0)
    radio = Lossy()
    radio.tune(CENTRE, 0.0)
    run_clear(CFG, radio, [framed(bar)], CENTRE, max_seconds=60.0, log=lambda m: None)
    assert radio.hops.count(CENTRE) >= 3
    assert not any("page changed" in t for t in bar.said)


def test_a_new_page_still_ends_the_joined_picture(monkeypatch) -> None:
    monkeypatch.setattr(post, "AGREE", 0.5)           # the simulated high slice is a little noisier

    class Other(Wide):
        def page_at(self, t: int) -> np.ndarray:
            return page() if t < 36 * FS else 1 - page()

    bar = Bar(join_mode="Automatic", join_between_s=0, join_rounds=2, join_listen_s=2.0)
    radio = Other()
    radio.tune(CENTRE, 0.0)
    run_clear(CFG, radio, [framed(bar)], CENTRE, max_seconds=45.0, log=lambda m: None)
    assert any("passes joined" in t or "pass joined" in t for t in bar.said), bar.said
    assert any("page changed" in t for t in bar.said), bar.said


def test_join_now_says_what_it_waits_for_and_gives_up_on_a_faint_picture() -> None:
    class Folder:
        locked, quality, seconds, resets, moving, layer, known, contrast = \
            True, 0.3, 20.0, 0.0, 0.002, None, np.ones(4), 1.0
        follow, beats, LOOKS = False, 100, 4

    o = options.Options(remember=False)
    said: list[str] = []
    p = post.Post(CFG, Stub(), 100e6, 1, o, said.append)
    f = Folder()
    o.ask("join")
    for t in range(0, 70):
        p.tick(f, float(t), 0.0, False)
        if t == 1:
            assert p.progress == "Too faint"
    assert any("too faint" in s for s in said) and p.progress == ""
    f.quality, f.moving = 0.9, 0.08
    o.ask("join")
    p.tick(f, 80.0, 0.0, False)
    assert p.progress == "Screen moving"


def test_a_stray_tone_is_taken_out_but_page_detail_kept() -> None:
    rng = np.random.default_rng(1)
    spec = rng.standard_normal(4000) + 1j * rng.standard_normal(4000)
    outer = np.abs(np.fft.fftfreq(4000, 1 / 4000)) > 1000
    page = spec.copy()
    join._untone(page, outer, join.Blend.TONE)
    assert np.array_equal(page, spec)                 # detail spread out: nothing taken
    spec[2500] = 400                                  # one strong tone beside the band
    join._untone(spec, outer, join.Blend.TONE)
    assert spec[2500] == 0 and np.count_nonzero(spec == 0) == 1


def test_settings_are_kept_in_their_range_and_remembered(tmp_path) -> None:
    o = options.Options(tmp_path / "o")
    assert o.join_mode == "Manual" and o.join_rounds == 4
    o.set("join_listen_s", 99)
    o.set("join_mode", "Sometimes")
    o.set("join_step", 0.33)
    again = options.Options(tmp_path / "o")
    assert again.join_listen_s == 10.0 and again.join_mode == "Manual"   # unknown word: default
    assert abs(again.join_step - 0.35) < 1e-9
    assert not again.take("join")
    again.ask("join")
    assert again.take("join") and not again.take("join")


def test_no_joining_when_it_is_off_or_the_radio_cannot_hop() -> None:
    bar = Bar(join=False, join_mode="Automatic")
    bar.options.ask("join")
    radio = Wide()
    radio.tune(CENTRE, 0.0)
    run_clear(CFG, radio, [framed(bar)], CENTRE, max_seconds=25.0, log=lambda m: None)
    assert radio.hops == []
    assert any("turn on Slice joining first" in t for t in bar.said)


def test_motion_following_off_skips_the_search_for_changes(monkeypatch) -> None:
    def never(*_a):
        raise AssertionError("looked for changes")

    class Off:
        options = options.Options(remember=False)
        look = None

        def say(self, text):
            pass

        def status(self, s):
            pass

    Off.options.set("follow", False)
    Off.options.set("join", False)

    class Window(Keep):
        sidebar = Off()

    monkeypatch.setattr(clear.ClearFolder, "_change", never)
    monkeypatch.setattr(clear.ClearFolder, "_carry", never)
    radio = Wide(can_hop=False)
    radio.tune(CENTRE, 0.0)
    folder = run_clear(CFG, radio, [Window()], CENTRE, max_seconds=8.0, log=lambda m: None)
    assert folder.locked and not folder.follow


def tiny_foldnet(rng: np.random.Generator, out: float = 0.1) -> dict[str, np.ndarray]:
    """A FoldNet as small as can be, with random weights: the shapes are what matter here."""
    c = 4
    w = {"n": np.array(1), "levels": np.array(3), "i.weight": rng.standard_normal((c, 2, 3, 3)) * 0.1,
         "o.weight": rng.standard_normal((2, c, 3, 3)) * out}
    for j, (r, s) in enumerate(((2, 1), (2, 1), (2, 2))):
        w[f"dn.{j}.weight"] = rng.standard_normal((c, c, r, s)) * 0.1
        w[f"up.{j}.weight"] = rng.standard_normal((c, c, r, s)) * 0.1
    for name in ("d.0", "d.1", "d.2", "d.3", "e.0", "e.1", "e.2"):
        for half in "ab":
            w[f"{name}.0.{half}.weight"] = rng.standard_normal((c, c, 3, 3)) * 0.1
    return {k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in w.items()}


def test_foldnet_cleans_any_size_and_level() -> None:
    from rephos.restore import foldclean

    rng = np.random.default_rng(5)
    z = (rng.standard_normal((53, 33)) + 1j * rng.standard_normal((53, 33))).astype(np.complex64)
    w = tiny_foldnet(rng, out=0.0)
    assert np.allclose(foldclean.clean(w, z), z, atol=1e-5)    # says no noise: all of it stays
    w = tiny_foldnet(rng)
    y = foldclean.clean(w, z)
    assert y.shape == z.shape and np.isfinite(y).all() and not np.allclose(y, z)
    assert np.allclose(foldclean.clean(w, 5 * z), 5 * y, atol=1e-4)


def test_foldnet_switch_cleans_the_live_average(tmp_path, monkeypatch) -> None:
    from rephos.live.post import Post, wait_idle
    from rephos.restore import foldclean

    w = tiny_foldnet(np.random.default_rng(6))
    np.savez(tmp_path / "foldnet.npz", **w)
    monkeypatch.setenv("REPHOS_FOLDNET", str(tmp_path / "foldnet.npz"))
    o = options.Options(remember=False)
    o.set("foldnet", True)
    said = []
    post = Post(CFG, Stub(), 100e6, 1, o, said.append)
    img = (np.random.default_rng(7).standard_normal((VT, 33)) * (1 + 1j) + 20).astype(np.complex64)
    assert post.clean(img, 0.0) is img                         # the first one comes a little later
    end = time.monotonic() + 10
    while post.cleaner.result is None and not post.cleaner.error and \
            time.monotonic() < end:
        time.sleep(0.01)
    wait_idle(post)
    out = post.clean(img, 1.0)
    assert np.allclose(out, foldclean.clean(w, img), atol=1e-3)
    assert post.clean(img + 0.01, 1.2) is not img                 # small changes keep it
    post.noise_share = 0.07                                      # cleaner: counts a little less
    assert np.allclose(post.clean(img, 1.3), img - 0.95 * post.noise, atol=1e-3)
    post.noise_share = 0.01                                      # clean already: left as it is
    assert post.clean(img, 1.4) is img
    post.noise_share = 1.0
    other = np.roll(img, 7, axis=1)       # the page moved, the level stayed: start afresh
    post.still = False                    # ... and goes on moving: no cleaning meanwhile
    assert post.clean(other, 1.5) is other and post.noise is None
    assert post.cleaner.idle and post.clean(other, 1.6) is other and post.cleaner.idle
    post.still = True
    o.set("foldnet", False)
    assert post.clean(img, 2.0) is img
    o.set("foldnet", True)
    monkeypatch.setenv("REPHOS_FOLDNET", str(tmp_path / "missing.npz"))
    post2 = Post(CFG, Stub(), 100e6, 1, o, said.append)
    post2.clean(img, 0.0)
    while not post2.cleaner.idle:
        time.sleep(0.01)
    post2.clean(img, 0.1)
    assert not o.foldnet and any("FoldNet failed" in t for t in said)


@pytest.fixture
def window():
    pytest.importorskip("tkinter")
    pytest.importorskip("PIL.ImageTk")
    from rephos.live.io import TkSink

    try:
        w = TkSink(400, 300, sidebar=True)
    except ConnectionError as e:             # no display
        pytest.skip(str(e))
    yield w
    w.close()


def test_switches_ask_before_turning_on_and_names_tell_pros_and_cons(window, monkeypatch) -> None:
    bar = window.sidebar
    bar.open("Post")
    follow = options.BY_KEY["follow"]
    bar.switch(follow)                          # on -> off at once
    assert not bar.options.follow and bar.popup is None
    bar.switch(follow)                          # off -> on: asks first
    assert bar.popup is not None and not bar.options.follow
    bar.popup_buttons[1].event_generate("<Button-1>")     # Cancel
    window.poll()
    assert bar.popup is None and not bar.options.follow
    bar.switch(follow)
    bar._answered(lambda: bar._set("follow", True))
    assert bar.options.follow and bar.switches["follow"].cget("text") == "On"
    bar.explain(options.BY_KEY["join"])
    texts = [w.cget("text") for w in bar.popup.winfo_children() if w.winfo_class() == "Label"]
    assert "1. Pros" in texts and "2. Cons" in texts
    bar.close_popup()
    monkeypatch.setattr("rephos.live.sidebar.foldnet_missing", lambda: "no model here")
    bar.switch(options.BY_KEY["foldnet"])
    assert len(bar.popup_buttons) == 1 and not bar.options.foldnet
    bar.close_popup()


def test_advanced_settings_change_and_remember(window) -> None:
    bar = window.sidebar
    bar.open("Post")
    bar.show_advanced()
    assert bar.popup is not None
    rounds = options.SETTING["join_rounds"]
    bar.nudge(rounds, 1)
    assert bar.options.join_rounds == 5
    assert bar.setting_shown["join_rounds"].cget("text") == "5"
    gap = options.SETTING["join_between_s"]
    bar.nudge(gap, 1)                                    # does nothing in Manual: shown off
    assert bar.options.join_between_s == 15.0
    assert bar.setting_shown["join_between_s"].cget("fg") != bar.setting_shown["join_rounds"].cget("fg")
    assert bar.setting_shown["join_step"].cget("text") == "60 %"
    bar.set_setting(options.SETTING["join_mode"], "Automatic")
    bar.nudge(gap, 1)
    assert bar.options.join_between_s == 20.0
    assert bar.options.join_mode == "Automatic"
    for _ in range(30):
        bar.nudge(options.SETTING["join_listen_s"], 1)
    assert bar.options.join_listen_s == 10.0
    assert bar.setting_shown["join_listen_s"].cget("text") == "10 s"
    bar.reset_settings()
    assert bar.options.join_mode == "Manual" and bar.options.join_rounds == 4
    bar.close_popup()
    bar.ask_join()
    assert bar.options.take("join")
    bar._set("join", False)
    bar.ask_join()
    assert not bar.options.take("join")


def test_slices_as_the_radio_sent_them_join_the_same(monkeypatch) -> None:
    """8-bit samples or complex ones, in C or numpy: one and the same average frame."""
    from rephos.live.folder import cu8_to_complex

    rng = np.random.default_rng(5)
    raw = rng.integers(0, 256, (20 * join.ROW, 2), np.uint8)
    args = 123456, 0.0123, 1666.7, 1650
    out = [join._frame(x, *args) for x in (raw, cu8_to_complex(raw.ravel()))]
    monkeypatch.setattr(join, "compiled", None)
    out += [join._frame(x, *args) for x in (raw, cu8_to_complex(raw.ravel()))]
    for other in out[1:]:
        # a sample on the border of two values may land in either
        assert np.mean(np.abs(out[0] - other)) < 1e-3 * np.mean(np.abs(other))


def test_the_joined_picture_follows_every_live_one() -> None:
    """It was drawn anew once a second only, so with slices joined the live view went from four
    pictures a second to one."""
    from rephos.live.post import Post

    post = Post(CFG, None, 100e6, 1, None, lambda text: None)
    rng = np.random.default_rng(2)
    live = (rng.standard_normal((VT, 20)) + 1j * rng.standard_normal((VT, 20))).astype(np.complex64)
    assert post.detail(live, (2, 3)) is None                  # nothing joined yet
    post.blend.take(np.ones(4 * live.size, complex), 1.0, (VT, 80))
    first = post.detail(live, (2, 3))
    assert first.dtype == np.complex64 and first.shape == (HG, W)
    assert (post.detail(live, (2, 3)) == first).all()
    assert (post.detail(2 * live, (2, 3)) != first).any()
    assert (post.detail(live, (2, 4)) != first).any()


def test_a_pass_asked_for_counts_before_the_radio_begins_it() -> None:
    """Samples already waiting were looked at first, and each started and lost another pass."""
    radio = Wide()
    radio.tune(CENTRE, 0.0)
    hopper = join.Hopper(radio, CENTRE, FS, listen_s=1.0)
    assert not hopper.asked
    hopper.begin()
    assert hopper.asked and not hopper.busy
    hopper.route(bytes(2000), 0)
    assert hopper.asked and hopper.busy

    bar = Bar(join_rounds=3, join_listen_s=2.0)
    bar.options.ask("join")
    run_clear(CFG, radio, [framed(bar)], CENTRE, max_seconds=60.0, log=lambda m: None)
    assert len(radio.hops) == 9                         # below, above and back, for every pass


def test_one_noisy_spot_does_not_count_as_a_moving_screen() -> None:
    """Live on a still page one tile in a few hundred kept flagging change; joining never began."""
    class Folder:
        locked, quality, seconds, resets, moving, layer, known, contrast = \
            True, 0.9, 20.0, 0.0, 0.004, None, np.ones(4), 1.0
        all_calm, follow, beats, LOOKS = False, False, 100, 4

        def picture(self):
            return np.ones((40, 30), np.complex64)

    o = options.Options(remember=False)
    p = post.Post(CFG, Stub(), 100e6, 1, o, lambda m: None)
    o.ask("join")
    p.tick(Folder(), 30.0, 0.0, False)
    assert p.why == ""                     # nothing to wait for: the pass can begin


def test_a_jolt_from_lost_samples_is_not_a_new_page() -> None:
    """Live: lost samples put right reset 40 % of the page at once and cut the average from 30 s to
    26 s on a still page; that ended the joined picture."""
    class Folder:
        locked, quality, seconds, resets, moving, layer, known, contrast = \
            True, 0.9, 30.0, 0.0, 0.0, None, np.ones(4), 1.0
        all_calm, follow, beats, LOOKS, slips = True, False, 100, 4, 0

    said: list[str] = []
    o = options.Options(remember=False)
    p = post.Post(CFG, Stub(), 100e6, 1, o, said.append)
    f = Folder()
    p.tick(f, 30.0, 0.0, False)
    p.blend.rounds = 1                               # as if a pass was joined
    f.slips, f.resets, f.seconds = 1, 0.4, 26.5
    p.tick(f, 30.1, 0.0, False)
    f.resets = 0.0
    for t in np.arange(30.2, 34.0, 0.1):
        f.seconds += 0.1
        p.tick(f, float(t), 0.0, False)
    assert p.blend.rounds == 1 and not any("page changed" in s for s in said), said
    f.seconds, f.resets = 0.5, 0.9                    # a real new page later still counts
    p.tick(f, 34.1, 0.0, False)
    assert any("page changed" in s for s in said), said


def test_joining_ends_only_when_the_page_looks_different() -> None:
    """Lucas: joining always stopped with "page changed" when it did not. A doubtful change is
    checked against the page as it was when joining began."""
    rng = np.random.default_rng(4)
    page = (rng.random((40, 30)) + 1j * rng.random((40, 30))).astype(np.complex64)

    class Folder:
        locked, quality, seconds, resets, moving, layer, known, contrast = \
            True, 0.9, 30.0, 0.0, 0.0, None, np.ones(4), 1.0
        all_calm, follow, beats, LOOKS, slips = True, False, 100, 4, 0
        shown = page

        def picture(self):
            return self.shown

    said: list[str] = []
    o = options.Options(remember=False)
    p = post.Post(CFG, Stub(), 100e6, 1, o, said.append)
    f = Folder()
    p.tick(f, 30.0, 0.0, False)
    p.blend.rounds, p.page = 1, post._detail(page)
    f.resets, f.seconds = 0.9, 0.5                  # much of the average starts over...
    f.shown = page + 0.05 * rng.standard_normal(page.shape)
    for t in np.arange(30.1, 35.0, 0.1):
        p.tick(f, float(t), 0.0, False)
        f.resets, f.seconds = 0.0, f.seconds + 0.1
    assert p.blend.rounds == 1 and not any("page changed" in s for s in said), said
    f.resets, f.seconds = 0.9, 0.5                  # ... and now a different page
    f.shown = (rng.random((40, 30)) + 1j * rng.random((40, 30))).astype(np.complex64)
    for t in np.arange(35.1, 39.0, 0.1):
        p.tick(f, float(t), 0.0, False)
        f.resets, f.seconds = 0.0, f.seconds + 0.1
    assert any("page changed" in s for s in said), said


def test_a_noisy_pass_counts_for_less_instead_of_being_lost() -> None:
    """Lucas: every pass was skipped as too noisy on a weaker signal. Passes now count by how clean
    their high slice was; only really bad ones (lost samples, a busy graphics card) are skipped."""
    assert post.ALONE <= 0.6
    rng = np.random.default_rng(6)
    truth = rng.standard_normal(400) + 1j * rng.standard_normal(400)
    clean = truth + 0.1 * rng.standard_normal(400)
    noisy = truth + 2.0 * rng.standard_normal(400)
    even, weighted = join.Blend(), join.Blend()
    for b, a in ((even, 0.95), (weighted, 0.95)):
        b.take(clean, 1.0, (20, 20), agree=a)
    even.take(noisy, 1.0, (20, 20), agree=0.95)       # as if it were as clean as the first
    weighted.take(noisy, 1.0, (20, 20), agree=0.65)
    def err(b):
        return float(np.abs(b.sum / (b.weight + b.DOUBT) - truth).mean())
    assert err(weighted) < err(even)
    assert join.Blend.worth(0.95) > 5 * join.Blend.worth(0.65)


def test_noisy_passes_averaged_first_beat_each_pass_joined_on_its_own() -> None:
    """Lucas: clean the passes up before they are joined. Each slice is averaged over the passes,
    moved onto the first (another delay and phase every pass), before one join."""
    rng = np.random.default_rng(3)
    v, per = 20, 10
    line = np.arange(-300, 300)
    truth = (rng.standard_normal(len(line)) + 1j * rng.standard_normal(len(line))) / np.sqrt(2)

    def heard(noise: float, delay: float, phase: float) -> join.Spectrum:
        step = np.exp(1j * phase - 2j * np.pi * (line - line[0]) * delay / (v * per))
        def half():
            return (truth + noise * (rng.standard_normal(len(line))
                                     + 1j * rng.standard_normal(len(line)))) * step
        s1, s2 = half(), half()
        a = join._agree(line, s1, s2, v)
        return join.Spectrum(line, (s1 + s2) / 2, s1, s2, line * 1.0,
                             join._trust(line, s1, s2, line * 1.0, v, 1e3), a)

    pool = join.Pool(v, per, 1e3)
    passes = [heard(1.5, d, p) for d, p in ((0, 0), (1.3, 2.0), (-2.6, -1.0), (0.4, 0.5))]
    for p in passes:
        out = pool.add([p])[0]
    def err(s):
        return float(np.abs(s.s - truth).mean())
    assert pool.passes == 4
    assert out.agree > passes[0].agree + 0.2         # averaged halves agree far better
    assert err(out) < 0.7 * min(err(join._onto(passes[0], p, v * per)) for p in passes)
    noise = [join._agree(line, *np.exp(2j * np.pi * rng.random((2, len(line)))), v)
             for _ in range(5)]
    assert out.agree > post.AGREE > max(noise)       # noise alone stays below the limit


def test_averaging_can_be_turned_off_in_advanced_settings(monkeypatch) -> None:
    """Lucas: averaging as a choice in Advanced settings; on unless turned off. Off, each pass is
    joined on its own as before, and a pass too noisy alone is skipped."""
    from rephos.live.options import SETTING
    assert SETTING["join_average"].start == "On"
    assert SETTING["join_average"].choices == ("On", "Off")
    monkeypatch.setattr(post, "ALONE", 1.01)          # no pass alone is clean enough
    bar = Bar(join_rounds=2, join_listen_s=2.0, join_average="Off")
    bar.options.ask("join")
    radio = Wide()
    radio.tune(CENTRE, 0.0)
    run_clear(CFG, radio, [framed(bar)], CENTRE, max_seconds=40.0, log=lambda m: None)
    assert sum("skipped: too noisy" in t for t in bar.said) == 2, bar.said


def test_a_wide_radio_hears_how_far_off_the_frame_rate_is() -> None:
    """Half a sample from the first second to the last is enough to lose the finest detail."""
    rate, v_total, per_line, off = 8e6, 628, 211, 0.33
    frame_hz, bins = 60.3167, v_total * per_line
    rng, t = np.random.default_rng(3), np.arange(int(1.5 * rate))
    lines = np.fft.fftfreq(bins, 1 / bins)
    page = np.fft.ifft(np.fft.fft(np.repeat(rng.normal(size=(v_total // 4, per_line)), 4, 0).ravel())
                       * (np.abs(lines) < 0.45 * bins))
    page = (page + 1.0).astype(np.complex64)
    near = round(300e6 / frame_hz)                  # the comb's line next to the tuning
    at = (t * (frame_hz * (1 + off * 1e-6) / rate)) % 1
    beside = near * frame_hz * (1 + off * 1e-6) - 300e6
    x = page[(at * bins).astype(np.int64)] * np.exp(2j * np.pi * beside / rate * t).astype(np.complex64)
    x += (rng.normal(size=(len(t), 2)).astype(np.float32) * 2).view(np.complex64).ravel()
    s = join.spectrum(join.Slice(300e6, x), rate, frame_hz, v_total, per_line, edge=0.375)
    assert abs(s.ppm + off) < 0.01                   # it is late by less and less
    outer = np.abs(s.f) > 2.5e6
    assert s.w[outer].mean() > 0.75 * s.w[~outer].mean()
