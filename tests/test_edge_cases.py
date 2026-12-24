"""What `rephos live` says and does when there is no screen, more than one, or it goes away."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from test_scan import FS, Room, T
from test_sidebar import Strip, Window
from test_start import window  # noqa: F401

from rephos import cli
from rephos.live import auto, start
from rephos.live.radio import Found, RadioStopped, Recordings
from rephos.live.scan import Finder, Screen, Sighting
from rephos.live.sidebar import Status, doing

NAME = "800x600@60"
TWO = {m: T[m] for m in (NAME, "1280x720@60")}


class Changing(Room):
    """at: [(seconds, what happens then)]. dies: the radio gives nothing between these two times.
    drift: ppm per second that the radio's clock moves by."""

    def __init__(self, screens, at=(), dies=(np.inf, np.inf), drift: float = 0.0) -> None:
        super().__init__(screens, high_hz=300e6)
        self.at, self.dies, self.drift = list(at), dies, drift

    @property
    def now(self) -> float:
        return self.t / FS

    def chunks(self, nbytes: int):
        self.stopped = False
        for b in super().chunks(nbytes):
            while self.at and self.now > self.at[0][0]:
                self.at.pop(0)[1](self)
            if self.dies[0] < self.now < self.dies[1]:
                self.stopped = True
                return
            if self.drift:
                t = (np.arange(nbytes // 2) + self.t - nbytes // 2) / FS
                v = np.frombuffer(b, np.uint8) - 127.5
                x = (v[0::2] + 1j * v[1::2]) * np.exp(
                    1j * np.pi * ((self.drift * 1e-6 * self.freq_hz * t ** 2) % 2))
                b = np.clip(np.round(np.stack([x.real, x.imag], 1).ravel() + 127.5), 0, 255
                            ).astype(np.uint8).tobytes()
            yield b


class Picture:
    """A window that closes at `until`, on the room's clock."""

    def __init__(self, room: Room, until: float) -> None:
        self.room, self.until, self.notes = room, until, []

    def poll(self) -> bool:
        return self.room.now < self.until

    def show(self, g: np.ndarray) -> bool:
        return self.poll()

    def note(self, text: str) -> None:
        self.notes.append(text)


def live(room: Room, monkeypatch, until: float, modes=TWO) -> tuple[Picture, list[str]]:
    monkeypatch.setattr(auto.time, "monotonic", lambda: room.now)
    monkeypatch.setattr(auto.Watch.__init__, "__defaults__", (lambda: room.now,))
    view, said = Picture(room, until), []
    try:
        auto.run_auto(Finder(room, modes), [view], log=lambda m: said.append(m.strip()), first=True)
    except KeyboardInterrupt:                    # closed while it was searching
        pass
    return view, [m for m in said if m.startswith(("showing", "no clear", "can't hear"))]


def leak(strength: float = 0.2, contrast: float = 1.0) -> dict:
    return {h: (strength, contrast) for h in (2, 3, 4, 6)}


# ---- the radio


def test_a_radio_that_is_gone_is_not_no_screen() -> None:
    with pytest.raises(RadioStopped, match="plugged in"):
        Finder(Changing([(NAME, 0.0, leak())], dies=(0.0, np.inf)), TWO).sweep()


def test_a_hiccup_of_the_radio_does_not_end_the_search() -> None:
    room = Changing([(NAME, 0.0, leak())], dies=(0.05, 0.15))
    assert [s.name for s in Finder(room, TWO).sweep()] == [NAME]


def test_a_radio_unplugged_while_a_picture_is_shown(monkeypatch) -> None:
    with pytest.raises(RadioStopped):
        live(Changing([(NAME, 0.0, leak())], dies=(12.0, np.inf)), monkeypatch, 40.0)


def test_a_recording_too_short_to_use_says_so(tmp_path) -> None:
    f = tmp_path / "short.cu8"
    f.write_bytes(bytes(100))
    with pytest.raises(RadioStopped):
        Finder(Recordings(FS, {200e6: f}), {NAME: T[NAME]}).sweep()


def test_back_to_the_choice_of_radio_when_it_stops(window, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(start.Start.__init__, "__defaults__", (lambda: [Found("rtl:0", "RTL-SDR")],))
    closed, problems = [], []
    monkeypatch.setattr("rephos.live.io.TkSink", lambda *a, **kw: window)
    monkeypatch.setattr(cli, "_finder", lambda args, which=None: SimpleNamespace(
        radio=SimpleNamespace(close=lambda: closed.append(which))))
    choose = start.Start.choose

    def chosen(self, problem: str = ""):
        problems.append(problem)
        if len(problems) == 2:
            window._closed()
            return choose(self, problem)
        return "rtl:0"

    def run(finder, sinks, *a, **kw):
        window.show(np.zeros((60, 50), np.uint8))
        raise RadioStopped

    monkeypatch.setattr(start.Start, "choose", chosen)
    monkeypatch.setattr(auto, "run_auto", run)
    assert cli.main(["live"]) == 0
    assert problems[0] == "" and "plugged in" in problems[1] and closed == ["rtl:0"]


def test_a_range_without_any_multiple_is_an_error_and_not_an_empty_room() -> None:
    for wrong in ({"low_hz": 900e6, "high_hz": 200e6}, {"low_hz": 121e6, "high_hz": 122e6}):
        with pytest.raises(ValueError, match="nothing can be found"):
            Finder(Room([], high_hz=1000e6), {NAME: T[NAME]}, **wrong)


@pytest.mark.parametrize("wrong", [["--freq", "320.2"], ["--low", "100"], ["--screen", "0"]])
def test_slips_on_the_command_line(wrong, capsys) -> None:
    try:
        assert cli.main(["live", "--no-window", *wrong]) == 2
    except SystemExit as e:
        assert e.code == 2
    said = capsys.readouterr().err
    assert "320.2e6" in said or "100e6" in said or "counts from 1" in said


# ---- a signal without a picture


def test_a_locked_signal_without_a_picture_is_not_called_sure() -> None:
    def text(picture: bool | None, locked: bool = True) -> str:
        return doing(Status(locked, 1.0, 3.0, 0.0, FS, 0.0, np.zeros(0, np.complex64), picture))

    assert "100% sure" in text(True)
    assert "no picture" in text(False) and "sure" not in text(False) + text(None)
    assert text(False, locked=False).startswith("searching")


@pytest.mark.parametrize("contrast", [0.0, 1.0])
def test_the_window_knows_an_empty_page_from_a_picture(contrast) -> None:
    room = Room([(NAME, -11.0, {3: (0.2, contrast), 4: (0.2, contrast)})], high_hz=190e6)
    strip, said = Strip([], pictures=10**9), []
    auto.run_auto(Finder(room, {NAME: T[NAME]}), [Window(strip)], max_seconds=20,
                  log=said.append, first=True)
    assert strip.seen[-1].locked and strip.seen[-1].picture is (contrast > 0)
    assert any("no clear picture anywhere" in m for m in said) is (contrast == 0)


# ---- more than one screen


def screen(ppm: float, name: str = NAME, number: int = 1) -> Screen:
    s = Screen(name, T[name], ppm, {3: Sighting(3, 120e6, 0.0, 14.0, 8.0)})
    s.number = number
    return s


def test_screens_of_one_mode_are_numbered_and_keep_their_number() -> None:
    a, b, c, other = screen(3.0), screen(-20.0), screen(11.0), screen(3.0, "1280x720@60")
    auto.number([a, other])
    assert auto.names([a, other]) == [NAME, "1280x720@60"]
    # a new search: other objects, in another order, a little drift
    now = [b, c, screen(3.4)]
    auto.number(now, [a, other])
    assert auto.names(now) == [f"{NAME} #2", f"{NAME} #3", f"{NAME} #1"]


def test_a_screen_offered_last_does_not_start_the_search_over() -> None:
    """The mode with twice the lines is only offered once the sweep is through."""
    fast, slow = "1920x1080@120", "1920x1080@60"
    room = Room([])
    finder = Finder(room, {m: T[m] for m in (fast, slow)})
    at = 2 * T[slow].pixel_clock_hz
    finder.screens = [Screen(fast, T[fast], -4.0, {1: Sighting(1, at, 0.0, 13.6, 3.6)}),
                      Screen(slow, T[slow], -3.3, {2: Sighting(2, at, 200.0, 11.1, 6.9)})]
    finder.confirmed()
    first = finder.another()
    tuned = len(room.tuned)
    assert first.name == fast and not finder.unfinished
    assert finder.another() is None and len(room.tuned) == tuned


# ---- the screen goes away


def test_a_screen_that_changes_its_mode_is_followed(monkeypatch) -> None:
    def change(room: Room) -> None:
        room.screens[0][2].clear()
        room.screens[1][2].update(leak())

    room = Changing([(NAME, -11.0, leak()), ("1280x720@60", -11.0, {})], at=[(12.0, change)])
    _, said = live(room, monkeypatch, 60.0)
    assert NAME in said[0] and "1280x720@60" in said[-1]


def test_a_mode_that_is_changed_back_is_followed_too(monkeypatch) -> None:
    def to(mode: int):
        def change(room: Room) -> None:
            room.screens[1 - mode][2].clear()
            room.screens[mode][2].update(leak())
        return change

    room = Changing([(NAME, -11.0, leak()), ("1280x720@60", -11.0, {})],
                    at=[(12.0, to(1)), (60.0, to(0)), (108.0, to(1))])
    _, said = live(room, monkeypatch, 156.0)
    assert [m.split()[1] for m in said if m.startswith("showing")] == [NAME, "1280x720@60"] * 2


def test_a_screen_that_comes_back_is_shown_again_and_not_another_one(monkeypatch) -> None:
    """The neighbour's screen was in the list all along."""
    room = Changing([(NAME, -11.0, leak()), ("1280x720@60", 5.0, {})],
                    at=[(12.0, lambda r: r.screens[0][2].clear()),
                        (45.0, lambda r: r.screens[0][2].update(leak()))])
    view, said = live(room, monkeypatch, 70.0)
    assert any("is gone" in n for n in view.notes)
    assert [m.split()[1] for m in said if m.startswith("showing")] == [NAME, NAME]


def test_the_neighbour_does_not_take_over_when_the_antenna_moves(monkeypatch) -> None:
    """The screen is still there, but only at multiples that were not heard before."""
    def move(room: Room) -> None:
        room.screens[0][2].clear()
        room.screens[0][2].update({13: (0.3, 1.0)})
        room.screens[1][2].update({h: (0.5, 1.0) for h in (2, 3, 4, 6, 7)})

    room = Changing([(NAME, -11.0, {h: (0.3, 1.0) for h in (3, 4, 6, 7, 8, 9)}),
                     ("1280x720@60", 5.0, {})], at=[(12.0, move)])
    room.high_hz = 560e6
    _, said = live(room, monkeypatch, 60.0)
    shown = [m for m in said if m.startswith("showing")]
    assert len(shown) == 2 and NAME in shown[1] and "520.2 MHz" in shown[1]


def test_a_radio_that_warms_up_does_not_lose_the_screen(monkeypatch) -> None:
    room = Changing([(NAME, -11.0, {3: (0.2, 1.0), 4: (0.12, 1.0)})], drift=0.15,
                    at=[(25.0, lambda r: r.screens[0][2].update({3: (0.004, 1.0), 4: (0.2, 1.0)}))])
    _, said = live(room, monkeypatch, 38.0, {NAME: T[NAME]})
    shown = [m for m in said if m.startswith("showing")]
    assert "120.2 MHz" in shown[0] and "160.2 MHz" in shown[-1]
    assert not any(m.startswith("can't hear") for m in said)
