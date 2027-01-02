"""The strip beside the live picture: what it shows, and that the radio does what it asks for."""

from __future__ import annotations

import gc
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_scan import FS, Room, T

from rephos.live.auto import Shown, Watch, run_auto, run_fixed
from rephos.live.folder import cu8_to_complex
from rephos.live.look import HEAT, Look
from rephos.live.run import LiveConfig, run_clear
from rephos.live.scan import Finder, Screen, Sighting, measure, proven
from rephos.live.sidebar import (
    BINS,
    OFF_S,
    PIECES,
    Mark,
    Request,
    Status,
    Tuning,
    about,
    average_text,
    beside,
    length,
    spectrum,
    step_average,
)

ROOM = {3: (0.2, 0.3), 4: (0.12, 1.0), 6: (0.2, 0.1)}
ONE = {"800x600@60": T["800x600@60"]}


class Strip:
    """Stands in for the window's sidebar: asks for the next wish after a few pictures."""

    def __init__(self, wishes: list[Request], pictures: int = 3) -> None:
        self.wishes, self.pictures = wishes, pictures
        self.told: list[Tuning] = []
        self.seen: list[Status] = []
        self.count, self.done = 0, False
        self.mine = threading.current_thread()

    def tuned(self, t: Tuning) -> None:
        self.told.append(t)
        self.count = 0

    def status(self, s: Status) -> None:
        self.seen.append(s)
        self.count += 1

    def looking(self, text: str, freq_hz: float) -> None:
        assert threading.current_thread() is self.mine       # Tk breaks otherwise

    def take(self) -> Request | None:
        if self.count < self.pictures:
            return None
        self.count = 0
        if self.wishes:
            return self.wishes.pop(0)
        self.done = True
        return None


class Window:
    def __init__(self, strip: Strip) -> None:
        self.sidebar = strip

    def poll(self) -> bool:
        return not self.sidebar.done

    def show(self, g: np.ndarray) -> bool:
        return self.poll()


def test_live_graph_shows_a_tone_where_it_is() -> None:
    t = np.arange(BINS * PIECES) / FS
    level = spectrum(np.exp(2j * np.pi * 0.3e6 * t).astype(np.complex64))
    assert abs(level.argmax() - (0.3e6 / FS + 0.5) * BINS) <= 1
    assert spectrum(np.zeros(0, np.complex64)).shape == (BINS,)


def test_steps_stay_inside_what_there_is() -> None:
    assert (step_average(30, True), step_average(30, False)) == (60, 20)
    assert (step_average(120, True), step_average(1, False), step_average(7, True)) == (120, OFF_S, 10)
    assert step_average(OFF_S, False) == OFF_S and step_average(OFF_S, True) == 1
    assert average_text(OFF_S) == "Disabled" and average_text(30) == "up to 30 s"
    marks = [Mark(h, h * 40e6) for h in (3, 9, 11)]
    assert (beside(marks, 9, True).harmonic, beside(marks, 9, False).harmonic) == (11, 3)
    assert beside(marks, 11, True) is None


def test_a_bar_is_as_long_as_its_picture_is_clear() -> None:
    assert length(None) == length(0.0) == length(0.005) == length(-1.0) == 0.0
    assert 0 < length(0.03) < length(0.1) < length(1.0) < length(10.0) == length(100.0) == 1.0
    assert abs((length(2.0) - length(1.0)) - (length(0.4) - length(0.2))) < 1e-9
    assert "no picture" in about(Mark(4, 160e6, 40.0, 0.0))
    assert "clear in 8 s" in about(Mark(4, 160e6, 10.0, 0.1))
    assert "before" in about(Mark(4, 160e6, 10.0, 0.1, old=True))
    assert "not measured" in about(Mark(4, 160e6)) and "nothing" in about(Mark(4, 160e6, 0.0))


def test_bars_from_before_a_move_look_old_until_measured_again() -> None:
    def sighting(h: int, detail: float) -> Sighting:
        return Sighting(h, h * 40e6, 0.0, 20.0, 2.0, detail=detail)

    screen = Screen("800x600@60", T["800x600@60"], 0.0, {h: sighting(h, 1.0) for h in (3, 4, 6)})

    def survey(s: Screen, everything: bool = False, only=None) -> bool:
        s.sightings = {h: sighting(h, 0.5) for h in heard}
        return bool(heard)

    shown = Shown(SimpleNamespace(survey=survey, low=100e6, high=290e6), screen)
    old = lambda: {m.harmonic for m in shown.marks() if m.old}               # noqa: E731
    heard = [3, 4, 6]
    assert shown.survey() and not old()
    heard = [4]
    assert shown.survey(moved=True, few=True) and old() == {3, 6}
    shown.learn(2.0, 5.0)                         # the picture on show knows better
    assert [m.detail for m in shown.marks() if m.harmonic in (4, 6)] == [2.0, 0.5]
    heard = [3, 4]
    assert shown.survey(everything=True) and not old()
    assert {m.harmonic: m.signal for m in shown.marks()}[6] == 0.0


def test_the_picture_on_show_tells_how_clear_it_is() -> None:
    """On the same scale as the short listen, and next to nothing for an empty page."""
    t = T["800x600@60"]
    for contrast, low, high in ((1.0, 0.6, 1.7), (0.0, 0.0, 0.0)):
        room = Room([("800x600@60", 0.0, {4: (0.2, contrast)})])
        room.tune(160.2e6, 0.0)
        folder = run_clear(LiveConfig(pixel_clock_hz=t.pixel_clock_hz), room,
                           [Window(Strip([], pictures=10**6))], 160.2e6, max_seconds=8.0,
                           log=lambda m: None)
        s = Sighting(4, 160.2e6, 4 * t.pixel_clock_hz - 160.2e6, 20.0)
        x = cu8_to_complex(room.read(0.5))
        short = measure(x, FS, s, Screen("800x600@60", t, 0.0))[0]
        if contrast:
            assert low < folder.detail / short < high
        else:
            assert proven(folder.detail, folder.looked_s) == 0.0


def test_a_faint_picture_that_reads_after_a_while_has_a_bar() -> None:
    t, room = T["800x600@60"], Room([("800x600@60", 0.0, {4: (0.2, 0.2)})])
    room.tune(160.2e6, 0.0)
    folder = run_clear(LiveConfig(pixel_clock_hz=t.pixel_clock_hz), room,
                       [Window(Strip([], pictures=10**6))], 160.2e6, max_seconds=16.0,
                       log=lambda m: None)
    assert 0.0 < folder.detail < 0.1
    assert 0.0 < length(proven(folder.detail, folder.looked_s)) < 0.6
    assert proven(0.06, 0.5) == 0.0          # in a short listen that much is chance


def test_loss_is_what_this_picture_misses_now() -> None:
    """Not what went by while the program was busy with something else."""
    class Slow(Room):
        def chunks(self, nbytes: int):
            for i, b in enumerate(super().chunks(nbytes)):
                self.last_gap_bytes = 0 if 0 < i < 40 else nbytes
                yield b

    strip, room = Strip([], pictures=10**6), Slow([("800x600@60", 0.0, ROOM)])
    room.tune(160.2e6, 0.0)
    run_clear(LiveConfig(pixel_clock_hz=T["800x600@60"].pixel_clock_hz), room, [Window(strip)], 160.2e6,
              max_seconds=20.0, log=lambda m: None)
    lost = [s.lost for s in strip.seen]
    assert lost[0] == lost[2] == 0.0 and 0.2 < lost[-1] < 0.5


def test_the_radio_follows_the_sidebar() -> None:
    room = Room([("800x600@60", -12.0, ROOM)], high_hz=290e6)
    strip = Strip([Request("measure"), Request("harmonic", 3), Request("average", 5.0),
                   Request("gain", 20.0), Request("automatic")])
    run_auto(Finder(room, ONE), [Window(strip)], LiveConfig())
    assert not strip.wishes
    first, all_heard, band, average, gain, back = strip.told
    assert (first.harmonic, first.automatic) == (4, True)
    heard = {m.harmonic: m.signal for m in all_heard.marks}
    assert set(heard) == {3, 4, 5, 6, 7}
    assert all(heard[h] > 0 for h in ROOM) and heard[5] == heard[7] == 0
    assert (band.harmonic, band.automatic) == (3, False)
    assert abs(band.freq_hz - 120e6) < 0.5e6
    assert (average.longest_s, average.harmonic) == (5.0, 3)
    assert (gain.gain_db, gain.harmonic, gain.longest_s, gain.automatic) == (20.0, 3, 5.0, False)
    assert (back.harmonic, back.automatic, back.longest_s) == (4, True, 5.0)
    assert all(len(s.samples) == BINS * PIECES for s in strip.seen)


def test_first_screen_comes_at_once_and_the_others_when_asked() -> None:
    both = {n: T[n] for n in ("800x600@60", "1280x720@60")}
    room = Room([("800x600@60", -12.0, {3: (0.2, 1.0), 4: (0.2, 1.0), 6: (0.2, 1.0)}),
                 ("1280x720@60", 20.0, {2: (0.2, 1.0), 3: (0.2, 1.0)})], high_hz=290e6)
    strip = Strip([Request("search"), Request("screen", 0), Request("screen", 1)], pictures=2)
    run_auto(Finder(room, both), [Window(strip)], LiveConfig(), first=True)
    quick = strip.told[0]
    full = next(t for t in strip.told if len(t.screens) > 1)      # it may tell of its picture before
    assert quick.partial and len(quick.screens) == 1
    assert sorted(full.screens) == sorted(both)
    assert full.screens[full.screen] == quick.screens[0]         # still the same one on show
    assert {t.screens[t.screen] for t in strip.told[strip.told.index(full) + 1:]} == set(both)


def test_nothing_found_can_be_looked_for_again() -> None:
    room, strip = Room([], high_hz=290e6), Strip([])
    said = []

    def look_again() -> Request:             # by now the antenna has moved
        strip.take = lambda: Strip.take(strip)
        room.screens = Room([("800x600@60", -12.0, ROOM)]).screens
        return Request("search")

    strip.take = look_again
    strip.say = said.append
    run_auto(Finder(room, ONE), [Window(strip)], LiveConfig())
    assert len(said) == 1
    assert strip.told[0].harmonic == 4


def test_a_click_ends_a_long_measurement() -> None:
    room = Room([("800x600@60", -12.0, ROOM)], high_hz=500e6)
    strip = Strip([Request("measure")])
    strip.asked = None
    take = strip.take

    def take_click() -> Request | None:
        asked, strip.asked = strip.asked or take(), None
        return asked

    def looking(text: str, freq_hz: float) -> None:
        if len(strip.told) == 1 and "(3 of" in text:         # busy with "measure" by now
            strip.asked = Request("harmonic", 6)
            tuned.append(len(room.tuned))

    tuned: list[int] = []
    strip.take, strip.looking = take_click, looking
    run_auto(Finder(room, ONE), [Window(strip)], LiveConfig())
    assert [t.harmonic for t in strip.told] == [4, 6]
    assert len(tuned) == 1 and len(room.tuned) == tuned[0] + 1       # straight there


def test_a_fainter_signal_with_a_good_picture_is_left_alone() -> None:
    now = [0.0]

    class Folder:
        locked, quality, looks = True, 0.8, 0
        start = SimpleNamespace(rider=SimpleNamespace(level=10.0, noise=1.0))

    def watch(seconds: float) -> str:
        for _ in range(int(seconds)):
            now[0] += 1
            if why := w.again(Folder):
                return why
        return ""

    w = Watch(clock=lambda: now[0])
    assert watch(20) == ""
    Folder.start.rider.level = 2.0
    assert watch(60) == ""                   # looking elsewhere would only make it stand still
    Folder.quality = 0.3
    assert watch(10) == Watch.FADED
    w.start()
    Folder.quality, Folder.start.rider.level = 0.8, 10.0
    assert watch(20) == ""
    Folder.start.rider.level = 0.5           # only the average is still good
    assert watch(10) == Watch.FADED


def test_no_command_is_the_live_view(monkeypatch) -> None:
    from rephos import cli

    seen = []
    monkeypatch.setattr(cli, "cmd_live", lambda args: seen.append((args.cmd, args.freq)) or 0)
    assert cli.main([]) == 0 and seen == [("live", None)]


def test_a_band_never_heard_can_be_tried() -> None:
    room = Room([("800x600@60", -12.0, ROOM)], high_hz=290e6)
    strip = Strip([Request("harmonic", 7), Request("harmonic", 4)])
    run_auto(Finder(room, ONE), [Window(strip)], LiveConfig())
    assert [t.harmonic for t in strip.told] == [4, 7, 4]


def test_a_given_frequency_can_be_left_too() -> None:
    opened = []

    def open_source(freq_hz: float, gain_db: float, rate: float) -> Room:
        opened.append((round(freq_hz / 1e6, 1), gain_db))
        room = Room([("800x600@60", 0.0, ROOM)])
        room.tune(freq_hz, gain_db)
        return room

    t, strip = T["800x600@60"], Strip([Request("harmonic", 4), Request("gain", 30.0)])
    run_fixed(LiveConfig(pixel_clock_hz=t.pixel_clock_hz), open_source, [Window(strip)], 120.2e6, 40.0)
    assert opened == [(120.2, 40.0), (160.2, 40.0), (160.2, 30.0)]
    assert strip.told[0].automatic is None


def test_a_computer_that_misses_signal_gets_less_of_it(monkeypatch) -> None:
    from rephos.live.auto import Pace

    now = [0.0]
    with monkeypatch.context() as m:
        m.setattr("rephos.live.auto.time.monotonic", lambda: now[0])

        def late(share: float, seconds: float, pace: Pace, missed: list) -> bool:
            out = False
            for _ in range(int(seconds * 10)):
                now[0] += 0.1
                missed[0] += 0.1 * share
                out = out or pace.late(missed[0])
            return out

        pace, missed = Pace(), [0.0]
        assert not late(1.0, 3.0, pace, missed) and not late(0.02, 30.0, pace, missed)  # a hold-up
        assert late(0.3, 20.0, pace, missed)                                            # for good

    monkeypatch.setattr(Pace, "late", lambda self, dropped_s: True)
    opened, said = [], []

    def open_source(freq_hz: float, gain_db: float, rate: float) -> Room:
        opened.append((round(freq_hz / 1e6, 2), rate))
        room = Room([("800x600@60", 0.0, ROOM)])
        room.tune(freq_hz, gain_db)
        return room

    strip = Strip([])
    cfg = LiveConfig(pixel_clock_hz=T["800x600@60"].pixel_clock_hz, rate_sps=FS)
    monkeypatch.setattr(Room, "dropped_s", 0.0, raising=False)
    run_fixed(cfg, open_source, [Window(strip)], 120.2e6, 40.0, log=said.append, rates=(FS * 0.999,))
    assert opened == [(120.2, FS), (120.2, FS * 0.999)]
    assert any("--rate keeps it" in m for m in said)


def test_where_nothing_stood_out_the_tone_is_looked_for_again(monkeypatch) -> None:
    monkeypatch.setattr("rephos.live.auto.LOOK_AGAIN_S", 0.2)
    opened = []

    def open_source(freq_hz: float, gain_db: float, rate: float) -> Room:
        opened.append(freq_hz)                  # an empty room, until the third time
        room = Room([("800x600@60", 0.0, ROOM)] if len(opened) > 2 else [])
        room.tune(freq_hz, gain_db)
        return room

    class Until(Window):
        def poll(self) -> bool:
            return not (len(opened) > 2 and any(s.locked for s in self.sidebar.seen[-3:]))

    cfg = LiveConfig(pixel_clock_hz=T["800x600@60"].pixel_clock_hz)
    run_fixed(cfg, open_source, [Until(Strip([], 10**9))], 120.2e6, 40.0, max_seconds=60.0)
    assert len(opened) == 3


def test_a_radio_that_stops_is_started_again_and_the_window_stays(monkeypatch) -> None:
    monkeypatch.setattr("rephos.live.auto.RETRY_S", 0.01)
    opened, said, notes = [], [], []

    class Stops(Room):
        def chunks(self, nbytes: int):
            for i, b in enumerate(super().chunks(nbytes)):
                if i == 40:
                    self.stopped = True
                    return
                yield b

    class Noted(Window):
        def note(self, text: str) -> None:
            notes.append(text)

        def poll(self) -> bool:
            return len(opened) < 3              # closed by the user once it is back

    def open_source(freq_hz: float, gain_db: float, rate: float) -> Room:
        opened.append(freq_hz)
        if len(opened) == 2:
            raise ConnectionError("not there yet")
        room = (Stops if len(opened) == 1 else Room)([("800x600@60", 0.0, ROOM)])
        room.tune(freq_hz, gain_db)
        return room

    cfg = LiveConfig(pixel_clock_hz=T["800x600@60"].pixel_clock_hz)
    run_fixed(cfg, open_source, [Noted(Strip([], 10**9))], 120.2e6, 40.0, log=said.append)
    assert len(opened) == 3                     # stopped, not there, there again
    assert any("starting it again" in m for m in said) and any("plugged in" in m for m in notes)
    # without a window it ends, as nobody could see it wait
    opened[:] = []
    run_fixed(cfg, open_source, [], 120.2e6, 40.0, log=said.append)
    assert len(opened) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="a shell script stands in for rtl_sdr")
def test_rtl_sdr_says_that_it_stopped(monkeypatch, tmp_path) -> None:
    from rephos.live.io import RtlSdrSource

    exe = tmp_path / "rtl_sdr"
    exe.write_text("#!/bin/sh\nprintf 12345678\n")
    exe.chmod(0o755)
    monkeypatch.setattr("rephos.live.io.shutil.which", lambda name: str(exe))
    source = RtlSdrSource(100e6, FS, 40.0)
    assert list(source.chunks(8)) == [b"12345678"] and source.stopped
    source.close()


def test_colours_work_together_and_keep_the_order() -> None:
    from PIL import Image

    ramp = np.arange(256, dtype=np.uint8)[None]
    grey = Image.fromarray(ramp)
    out = {(i, h): np.asarray(Look(i, h).paint(grey)) for i in (False, True) for h in (False, True)}
    assert (out[False, False] == ramp).all() and (out[True, False] == ramp[:, ::-1]).all()
    assert tuple(out[False, True][0, 0]) == HEAT[0][1] and tuple(out[False, True][0, -1]) == HEAT[-1][1]
    assert (out[True, True] == out[False, True][:, ::-1]).all()
    lightness = out[False, True][0] @ np.array([0.299, 0.587, 0.114])
    assert (np.diff(lightness) > 0).all()
    assert (np.asarray(grey) == ramp).all()


def test_the_window_answers_while_the_radio_is_slow() -> None:
    class Slow(Room):
        def chunks(self, nbytes: int):
            for b in super().chunks(nbytes):
                time.sleep(0.25)
                yield b

    class Counted(Window):
        polls = 0

        def poll(self) -> bool:
            Counted.polls += 1
            return time.monotonic() < end

    room = Slow([("800x600@60", 0.0, ROOM)])
    room.tune(160.2e6, 0.0)
    end = time.monotonic() + 4.0
    run_clear(LiveConfig(pixel_clock_hz=T["800x600@60"].pixel_clock_hz), room,
              [Counted(Strip([], pictures=10**6))], 160.2e6, log=lambda m: None)
    assert time.monotonic() - end < 1.0
    assert Counted.polls > 60                    # about 16 pictures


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
    del w
    gc.collect()                             # here, not on a thread of the next test: Tk breaks


def tuning(**kw) -> Tuning:
    marks = [Mark(3, 120e6, 30.0, 0.5), Mark(4, 160e6, 0.0), Mark(6, 240e6),
             Mark(7, 280e6, 40.0, 0.01), Mark(8, 320e6, 20.0, 2.0, old=True)]
    return Tuning(**{"freq_hz": 120.2e6, "harmonic": 3, "gain_db": 40.0, "marks": marks,
                     "automatic": True, "screens": ["a", "b"], **kw})


def test_clicks_become_wishes(window) -> None:
    bar = window.sidebar
    bar.tuned(tuning())
    window.poll()
    bar._click(bar._y(240e6))
    assert bar.take() == Request("harmonic", 6)
    assert bar.take() is None
    bar.tuned(tuning(harmonic=6))
    bar.tuned(tuning())
    bar._click(bar._y(120e6))                        # already there
    bar._click(bar._y(700e6))                        # nothing near
    assert bar.take() is None
    for name, up, wish in (("Gain", True, Request("gain", 44.0)),
                           ("Average", False, Request("average", 20)),
                           ("Screen", False, Request("screen", 1)),
                           ("Band", True, Request("harmonic", 4))):
        bar.step(name, up)
        assert bar.take() == wish


def test_a_recording_only_has_its_averaging(window) -> None:
    bar = window.sidebar
    bar.tuned(tuning(gain_db=None, automatic=None, screens=["a"]))
    for name in ("Gain", "Band", "Screen"):
        bar.step(name, True)
    for what in ("automatic", "search", "measure"):
        bar.ask(what)
    assert bar.take() is None
    bar.step("Average", True)
    assert bar.take() == Request("average", 60)


def test_window_shows_and_saves(window, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert window.save() == "no picture yet"
    window.sidebar.tuned(tuning())
    x = np.random.default_rng(0).standard_normal((PIECES * BINS, 2)).astype(np.float32)
    window.sidebar.status(Status(True, 0.9, 3.0, 0.1, FS, -0.2e6, x.view(np.complex64).ravel()))
    assert window.show(np.zeros((600, 50), np.uint8))
    assert window.save().startswith("saved") and len(list(tmp_path.glob("rephos_*.png"))) == 1
    window.sidebar.toggle()
    window.sidebar.toggle()
    assert window.poll()


def shown(window) -> np.ndarray:
    from PIL import ImageTk

    return np.asarray(ImageTk.getimage(window._photo).convert("RGB"))


def test_colours_change_at_once_and_are_saved(window, tmp_path, monkeypatch) -> None:
    from PIL import Image

    monkeypatch.chdir(tmp_path)
    bar = window.sidebar
    bar.show_as(invert=True)                         # before there is any picture
    window.show(np.full((600, 50), 255, np.uint8))
    assert (shown(window) == 0).all()
    photo = window._photo
    bar.show_as(heat=True)                           # no new picture needed
    assert (shown(window) == HEAT[0][1]).all() and bar.look == Look(True, True)
    bar.show_as(invert=False)
    assert (shown(window) == HEAT[-1][1]).all()
    window.save()
    assert Image.open(next(tmp_path.glob("rephos_*.png"))).getpixel((5, 5)) == HEAT[-1][1]
    bar.show_as(heat=False)
    assert (shown(window) == 255).all() and window._photo is photo
    assert bar.take() is None                        # nothing for the radio to do


def test_the_window_shows_what_a_box_filter_gives(window) -> None:
    from PIL import Image

    rng = np.random.default_rng(1)
    for shape in ((600, 200), (1080, 123), (30, 2000)):       # wider, lower, narrower
        g = rng.integers(0, 256, shape, np.uint8)
        window.show(g)
        want = np.asarray(Image.fromarray(g).resize(window.size, Image.BOX))
        assert (shown(window)[..., 0] == want).all()
    picture = window._picture
    window.show(g)                                            # the same one is not drawn again
    assert window._picture is picture


def test_phase_shows_at_once_and_keeps_the_colours(window) -> None:
    bar, asked = window.sidebar, []
    bar.show_as(phase=True)                          # before there is any picture
    bar.show_as(phase=False)

    def redraw(phase: bool) -> np.ndarray:
        asked.append(phase)
        return np.full((600, 50), 255 if phase else 0, np.uint8)

    window.redraw = redraw
    window.show(redraw(False))
    bar.show_as(invert=True)
    assert asked == [False] and (shown(window) == 255).all()
    bar.show_as(phase=True)
    assert asked == [False, True] and (shown(window) == 0).all()
    bar.show_as(phase=False, heat=True)
    assert (shown(window) == HEAT[-1][1]).all()


def test_the_picture_changes_with_the_phase_setting() -> None:
    class Kept(Window):
        redraw = None
        frames: list = []

        def show(self, g: np.ndarray) -> bool:
            Kept.frames.append(g)
            assert (g == self.redraw(self.sidebar.look.phase)).all()
            return super().show(g)

    frames = {}
    for phase in (False, True):
        room = Room([("800x600@60", 0.0, ROOM)])
        room.tune(160.2e6, 0.0)
        strip, Kept.frames = Strip([], pictures=8), []
        strip.look = Look(phase=phase)
        run_clear(LiveConfig(pixel_clock_hz=T["800x600@60"].pixel_clock_hz), room, [Kept(strip)],
                  160.2e6, max_seconds=8, log=lambda m: None)
        frames[phase] = Kept.frames[-1]
    assert frames[True].shape == frames[False].shape and (frames[True] != frames[False]).any()


def test_tabs_keep_their_size_and_only_one_shows(window) -> None:
    bar = window.sidebar
    bar.tuned(tuning(screens=["1920x1080@59.94", "b"]))          # the longest there are
    window.poll()
    size = window.root.winfo_width(), window.root.winfo_height(), bar.range.winfo_height()
    for name in ("Picture", "Manual", "Live", "Manual"):
        bar.open(name)
        window.poll()
        assert [n for n, p in bar.pages.items() if p.winfo_ismapped()] == [name]
        assert size == (window.root.winfo_width(), window.root.winfo_height(),
                        bar.range.winfo_height())
        page = bar.pages[name]
        assert page.winfo_reqheight() <= page.winfo_height()
        assert page.winfo_reqwidth() <= page.winfo_width()


def test_typing_in_a_field_is_not_a_command(window) -> None:
    bar = window.sidebar
    bar.tuned(tuning())
    bar.open("Manual")
    window.poll()
    field = bar.fields["Frequency"]
    field.focus_force()
    window.poll()
    for key in ("a", "i", "h", "p", "minus", "1", "Tab"):
        field.event_generate(f"<{key}>" if len(key) > 1 else f"<Key-{key}>")
    window.poll()
    assert field.get() == "aihp-1"
    assert bar.take() is None and bar.look == Look() and bar.visible
    field.event_generate("<Escape>")
    assert window.poll()                             # leaves the field, not the program
    bar.fill()
    assert field.get() == "120.200" and bar.fields["Pixel clock"].get() == "40.000"
    bar.apply()
    assert bar.take() is None and "not built" in bar.state.cget("text")
    bar.status(Status(True, 0.9, 3.0, 0.1, FS, 0.0, np.zeros(BINS, np.complex64)))
    assert "not built" in bar.state.cget("text")     # long enough to read


def test_escape_closes_the_small_window_and_never_the_program(window) -> None:
    bar = window.sidebar
    window.root.focus_force()
    bar.show_popup("Title", [("", ["text"])], [("OK", None)])
    window.poll()
    bar.popup.focus_force()
    window.poll()
    bar.popup.event_generate("<Escape>")
    assert window.poll() and bar.popup is None
    window.root.focus_force()                          # no window manager does it in a test
    window.poll()
    for _ in range(3):
        window.root.event_generate("<Escape>")
        assert window.poll()
    assert "Ctrl+Q" in bar.state.cget("text")
    bar.open("Manual")
    window.poll()
    field = bar.fields["Frequency"]
    field.focus_force()
    window.poll()
    field.event_generate("<Control-q>")                # from anywhere in the window
    assert not window.poll()


def test_keys_change_the_colours(window) -> None:
    window.root.focus_force()
    window.poll()
    for key, look in (("i", Look(True)), ("h", Look(True, True)), ("i", Look(False, True)),
                      ("p", Look(False, True, True)), ("p", Look(False, True))):
        window.root.event_generate(f"<Key-{key}>")
        window.poll()
        assert window.sidebar.look == look


def test_quick_clicks_add_up_and_show_at_once(window) -> None:
    bar = window.sidebar
    bar.tuned(tuning(gain_db=20.0))
    shown = lambda: bar.rows["Gain"][1].cget("text")                         # noqa: E731
    for _ in range(3):
        bar.step("Gain", True)
    assert shown() == "32 dB" and bar.take() == Request("gain", 32.0)
    bar.tuned(tuning(gain_db=20.0, marks=()))        # news from before the radio got there
    assert shown() == "32 dB"
    bar.step("Gain", True)
    bar.tuned(tuning(gain_db=32.0))                  # there, but by now it should be more
    assert shown() == "36 dB" and bar.take() == Request("gain", 36.0)
    bar.tuned(tuning(gain_db=36.0))
    bar.tuned(tuning(gain_db=10.0))                  # the program's own choice
    assert shown() == "10 dB"


def test_a_band_that_fails_leaves_the_window_open(monkeypatch) -> None:
    """uConsole: a band switch whose harmonic fell outside the received band ended the program."""
    from rephos.live import auto

    room = Room([("800x600@60", -12.0, ROOM)], high_hz=290e6)
    strip = Strip([Request("harmonic", 7), Request("harmonic", 3)])
    real, calls, said = auto.run_clear, [], []

    def failing(cfg, source, sinks, freq_hz, **k):
        calls.append(freq_hz)
        if len(calls) == 2:
            raise ValueError("no harmonic of the pixel clock inside the received band")
        return real(cfg, source, sinks, freq_hz, **k)

    monkeypatch.setattr(auto, "run_clear", failing)
    run_auto(Finder(room, ONE), [Window(strip)], LiveConfig(), log=said.append)
    assert not strip.wishes and len(calls) >= 3          # still open, and the next click works
    assert any("back to the last one that worked" in m for m in said)
    assert strip.told[-1].harmonic == 3
