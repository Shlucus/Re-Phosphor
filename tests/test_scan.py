"""rephos live / scan with nothing typed in: a simulated room of leaking screens."""

from __future__ import annotations

import socket
import threading
import time

import numpy as np
import pytest

from rephos.live import auto, scan
from rephos.live.folder import cu8_to_complex
from rephos.live.mode import cvt_reduced, known_timings, lookup
from rephos.live.radio import Radio, Recordings, RtlTcpRadio, open_radio
from rephos.live.scan import Finder, Screen, Sighting, multiples, plan, reach

FS = 2.5e6
T = known_timings()


def picture(w: int, h: int, seed: int) -> np.ndarray:
    rng, s = np.random.default_rng(seed), np.full((h, w), 0.15, np.float32)
    for _ in range(14):
        y, x = rng.integers(0, h * 3 // 4), rng.integers(0, w * 3 // 4)
        s[y:y + rng.integers(h // 20, h // 4), x:x + rng.integers(w // 12, w // 3)] = rng.random()
    return s


class Room(Radio):
    """screens: [(mode, clock error in ppm, {multiple: (strength, contrast)})], noise has power 1.
    comb: a row of tones from something that is not a screen."""

    realtime = False

    def __init__(self, screens, comb_hz: float = 0.0, high_hz: float = 500e6) -> None:
        super().__init__(FS)
        self.high_hz, self.comb = high_hz, comb_hz
        self.rng, self.t = np.random.default_rng(0), 0
        self.screens = [(T[m], T[m].pixel_clock_hz * (1 + ppm * 1e-6), at,
                         picture(T[m].width, T[m].height, i)) for i, (m, ppm, at) in enumerate(screens)]
        self.tuned: list[float] = []

    def tune(self, freq_hz: float, gain_db: float) -> None:
        self.freq_hz, self.gain_db = float(freq_hz), float(gain_db)
        self.tuned.append(self.freq_hz)

    def chunks(self, nbytes: int):
        n = nbytes // 2
        while True:
            t = (np.arange(n) + self.t) / FS
            self.t += n
            x = (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)) / np.sqrt(2)
            for m, clock, at, img in self.screens:
                h = max(1, round(self.freq_hz / clock))
                if abs(h * clock - self.freq_hz) > FS / 2 or h not in at:
                    continue
                a, c = at[h]
                y, col = np.divmod(((t * clock + 12345.6) % (m.h_total * m.v_total)).astype(int),
                                   m.h_total)
                amp = np.full(n, a * (-0.25 + 0.4j))
                on = (col < m.width) & (y < m.height)
                amp[on] = a * (0.6 + 0.1j) + a * c * (img[y[on], col[on]] - 0.4) * (1 - 0.4j)
                x += amp * np.exp(2j * np.pi * (((h * clock - self.freq_hz) * t) % 1))
            if self.comb:
                k = round(self.freq_hz / self.comb)
                u = np.sin(np.pi * ((t * self.comb) % 1)) + 1e-9
                x += 0.06 * np.sin(np.pi * 75 * ((t * self.comb) % 1)) / u \
                    * np.exp(2j * np.pi * (((k * self.comb - self.freq_hz) * t) % 1))
            v = np.empty(2 * n, np.float32)
            v[0::2], v[1::2] = x.real, x.imag
            yield np.clip(np.round(v * 14 + 127.5), 0, 255).astype(np.uint8).tobytes()


SOME = {n: T[n] for n in ("800x600@60", "1280x720@60", "1920x1080@60", "1920x1080@50", "1920x1080@30",
                          "3840x2160@30", "1280x960@60", "1600x900@60", "1024x768@60",
                          "1920x1080@59.94")}


def test_reduced_blanking_matches_the_standard() -> None:
    t = cvt_reduced(1920, 1080, 60)
    assert (t.h_total, t.v_total, round(t.pixel_clock_hz / 1e4)) == (2080, 1111, 13850)
    t = cvt_reduced(2560, 1440, 60)
    assert (t.h_total, t.v_total, round(t.pixel_clock_hz / 1e4)) == (2720, 1481, 24150)


def test_plan_shows_every_mode_and_skips_every_tenth() -> None:
    hops = plan(T, FS, 100e6, 1000e6)
    seen: dict[str, set[int]] = {}
    for hop in hops:
        for name, h in hop.targets:
            assert abs(h * T[name].pixel_clock_hz - hop.freq_hz) < reach(T[name], FS)
            seen.setdefault(name, set()).add(h)
    for name, t in T.items():
        assert seen[name] >= set(multiples(t, 100e6, 1000e6)) or reach(t, FS) <= 0
    assert 400e6 not in [h * 40e6 for h in multiples(lookup("800x600@60"), 100e6, 1000e6)]


def test_nothing_there_gives_nothing() -> None:
    assert Finder(Room([], comb_hz=32990.742), SOME).sweep() == []


def test_two_screens_of_the_same_kind_are_told_apart_and_measured() -> None:
    room = Room([("1920x1080@60", 17.0, {1: (0.4, 0.1), 2: (0.3, 1.0), 3: (0.3, 0.2)}),
                 ("1920x1080@60", 12.4, {1: (0.12, 1.0), 2: (0.12, 0.2), 3: (0.12, 0.2)})])
    finder = Finder(room, SOME)
    found = finder.sweep()
    assert [s.name for s in found] == ["1920x1080@60"] * 2
    assert sorted(round(s.ppm) for s in found) == [12, 17]
    for s in found:
        ppm = s.ppm
        assert finder.survey(s)
        assert abs(s.ppm - ppm) < 0.3
        # the multiple with the most picture, not the one with the strongest tone
        assert s.best.harmonic == (2 if round(ppm) == 17 else 1)


@pytest.mark.parametrize("mode", ["1920x1080@30", "3840x2160@30", "1280x960@60"])
def test_modes_that_share_tones(mode: str) -> None:
    room = Room([(mode, -20.0, {h: (0.2, 1.0) for h in range(1, 8)})])
    finder = Finder(room, SOME)
    found = finder.sweep()
    assert len(found) == 1
    finder.survey(found[0])
    assert found[0].name == mode
    assert abs(found[0].ppm + 20) < 0.3


def test_a_mode_with_one_multiple_in_range_is_heard_twice() -> None:
    name = "1920x1080@144-rb2"
    room = Room([(name, -31.0, {1: (0.12, 0.8)})])
    found = Finder(room, {name: T[name]}, high_hz=500e6).sweep()
    assert [(s.name, s.twice) for s in found] == [(name, True)]


def test_a_weak_copy_beside_a_strong_screen_is_not_a_screen() -> None:
    strong, copy = (Screen(n, T[n], 0.0) for n in ("1920x1080@60", "1920x1080@120"))
    strong.sightings[4] = Sighting(4, 594e6, 200e3, 15.0, 12.0)
    copy.sightings[2] = Sighting(2, 594e6, 200.9e3, 13.0, 5.0)
    f = Finder(Room([]), SOME)
    f.screens = [copy, strong]
    assert f.confirmed() == [strong]
    copy.sightings[1] = Sighting(1, 297e6, 200e3, 13.0, 5.0)    # seen where the other is not
    assert f.confirmed() == [strong, copy]


def test_one_screen_is_not_also_the_mode_with_twice_the_lines() -> None:
    def screen(mode: str, ppm: float, at: dict[int, float]) -> Screen:
        clock = T[mode].pixel_clock_hz * (1 + ppm * 1e-6)
        return Screen(mode, T[mode], ppm, {h: Sighting(h, h * clock, 0.0, score)
                                           for h, score in at.items()}, twice=True)

    finder = Finder(Room([]))
    slow, fast = "1920x1080@60", "1920x1080@120"
    finder.screens = [screen(slow, -4.1, {2: 9.5, 4: 8.5}), screen(fast, -4.3, {1: 7.1, 2: 8.3})]
    assert [s.name for s in finder.confirmed()] == [slow]
    # really 120 Hz: every second copy of the slow reading is missing
    finder.screens = [screen(slow, -4.1, {4: 5.0}), screen(fast, -4.3, {2: 10.0})]
    assert fast in [s.name for s in finder.confirmed()]
    # another screen, with a clock of its own
    finder.screens = [screen(slow, -4.1, {4: 9.0}), screen(fast, 3.0, {2: 9.0})]
    assert len(finder.confirmed()) == 2


def test_frame_rate_steps_beside_a_tone_are_not_a_screen() -> None:
    """Taken from a real recording: the text on the page put tones 30 and 40 frames away."""
    def screen(ppm: float, at: dict[int, tuple[float, float]]) -> Screen:
        t = T["1920x1080@60"]
        return Screen("1920x1080@60", t, ppm, {h: Sighting(h, h * t.pixel_clock_hz, hz, 9.0, power)
                                               for h, (hz, power) in at.items()}, twice=True)

    finder = Finder(Room([]))
    real = screen(-3.8, {2: (-992.0, 6.9), 4: (-2239.0, 9.6)})
    finder.screens = [real, screen(-6.4, {2: (-992.0 - 1800, 4.5), 4: (-2239.0 - 2400, 5.1)})]
    assert finder.confirmed() == [real]
    # a second screen keeps its own clock, so its distance grows with the multiple
    finder.screens = [real, screen(-6.4, {2: (-992.0 - 770, 4.5), 4: (-2239.0 - 1540, 5.1)})]
    assert len(finder.confirmed()) == 2


def test_a_strong_signal_without_a_picture_is_not_promised() -> None:
    def text(detail: float, score: float = 14.0) -> str:
        at = {4: Sighting(4, 594e6, 0.0, score, detail=detail)}
        return auto.describe(Screen("1920x1080@60", T["1920x1080@60"], 0.0, at))

    assert "picture clear in about 1 s" in text(50.0)
    assert "picture maybe clear" in text(0.07)
    some = Screen("800x600@60", T["800x600@60"], 0.0, {h: Sighting(h, h * 40e6, 0.0, 14.0, detail=d)
                                                       for h, d in {17: 0.03, 19: -0.07}.items()})
    assert "copy-protected" in auto.describe(some)          # no more than chance
    assert "copy-protected" in text(0.0) and "too weak here" in text(0.0, 7.0)


def test_the_frame_around_a_picture_is_not_a_picture() -> None:
    # strong blanking, nothing of the content: 1. Content: 2
    room = Room([("800x600@60", 5.0, {14: (2.0, 0.0), 16: (0.5, 1.0)})], high_hz=700e6)
    finder = Finder(room, {"800x600@60": T["800x600@60"]}, low_hz=550e6, high_hz=650e6)
    found = finder.sweep()
    assert len(found) == 1 and finder.survey(found[0])
    seen = found[0].sightings
    assert found[0].best.harmonic == 16
    assert seen[14].detail is None or seen[14].detail < 0.1 * seen[16].detail


def test_a_radio_that_drifts_does_not_see_detail_on_an_empty_screen() -> None:
    mode = "800x600@60"
    finder = Finder(Room([(mode, 0.0, {14: (0.5, 0.0)})]), {mode: T[mode]})
    freq = 14 * T[mode].pixel_clock_hz
    s = Sighting(14, freq + 2e5, -2e5 + 70.0, 15.0, 9.0, 40.0)      # 70 Hz ago
    finder.radio.tune(s.freq_hz, s.gain_db)
    finder._judge(cu8_to_complex(finder.radio.read(0.5)), s, Screen(mode, T[mode], 0.0))
    assert abs(s.tone_hz + 2e5) < 5
    assert s.detail < 0.1


class Window:
    def __init__(self) -> None:
        self.frames = 0

    def show(self, g: np.ndarray) -> bool:
        self.frames += 1
        return True


def test_live_picks_again_when_the_signal_fades(monkeypatch) -> None:
    at = {3: (0.2, 1.0), 4: (0.12, 1.0)}
    room = Room([("800x600@60", -12.0, at)], high_hz=250e6)
    now = [0.0]
    monkeypatch.setattr(auto.time, "monotonic", lambda: room.t / FS)
    window, said = Window(), []
    finder = Finder(room, {"800x600@60": T["800x600@60"]})

    real = auto.run_clear

    def run(cfg, radio, sinks, freq_hz, **kw):
        now[0] += 1
        if now[0] == 1:                  # the antenna moves some seconds into the first picture
            start, stop = room.t, kw["stop"]

            def moved(folder) -> bool:
                if room.t - start > 7 * FS:
                    at[3], at[4] = (0.01, 1.0), (0.2, 1.0)
                return stop(folder)
            kw["stop"] = moved
        else:
            kw["max_seconds"] = 3.0
        return real(cfg, radio, sinks, freq_hz, **kw)

    monkeypatch.setattr(auto, "run_clear", run)
    auto.run_auto(finder, [window], max_seconds=60, log=said.append)
    shown = [m for m in said if m.startswith("showing")]
    assert len(shown) == 2 and "120.2" in shown[0] and "160.2" in shown[1]
    assert any("faded" in m for m in said)
    assert window.frames > 10


def test_the_finder_speaks_from_one_thread() -> None:
    """Its words go to a window, and Tk only listens to the thread that made it."""
    room = Room([("800x600@60", -12.0, {3: (0.2, 1.0), 4: (0.12, 1.0)})], high_hz=250e6)
    threads = set()
    finder = Finder(room, {"800x600@60": T["800x600@60"]},
                    log=lambda m: threads.add(threading.get_ident()))
    finder.survey(finder.sweep()[0])
    assert threads == {threading.get_ident()}


def test_live_shows_the_screen_with_a_picture_not_the_strongest() -> None:
    room = Room([("1280x720@60", 5.0, {2: (0.3, 0.0), 3: (0.3, 0.0)}),           # an empty page
                 ("800x600@60", -12.0, {3: (0.12, 1.0), 4: (0.12, 1.0)})], high_hz=250e6)
    finder = Finder(room, {m: T[m] for m in ("1280x720@60", "800x600@60")})
    said: list[str] = []
    shown = auto.run_auto(finder, [Window()], max_seconds=3, log=said.append)
    assert shown.name == "800x600@60"
    # told which one, that one it is
    shown = auto.run_auto(finder, [Window()], max_seconds=3, pick=1, log=said.append)
    assert shown.name == "1280x720@60"


def test_live_shows_the_first_screen_without_searching_on(monkeypatch) -> None:
    began = []
    real = auto.run_clear
    monkeypatch.setattr(auto, "run_clear", lambda *a, **kw: began.append(kw["start"]) or real(*a, **kw))

    def show(contrast: float) -> tuple[str, list[float], list[str]]:
        room = Room([("1280x720@60", 5.0, {2: (0.3, contrast), 3: (0.3, contrast)}),
                     ("800x600@60", -12.0, {4: (0.12, 1.0), 6: (0.12, 1.0)})], high_hz=250e6)
        finder = Finder(room, {m: T[m] for m in ("800x600@60", "1280x720@60")})
        said: list[str] = []
        looked = []
        look = finder.look
        finder.look = lambda x, freq, *a: looked.append(freq) or look(x, freq, *a)
        shown = auto.run_auto(finder, [Window()], max_seconds=3, log=said.append, first=True)
        return shown.name, looked, said

    name, looked, said = show(1.0)
    assert name == "1280x720@60"
    assert any("--full-search" in m for m in said)
    assert began[0] is not None              # what the last look heard starts the picture
    # nothing to see on the first one found: on to the next, without starting over
    name, more, _ = show(0.0)
    assert name == "800x600@60"
    assert len(looked) < len(more) == len(set(more))


def test_a_faint_picture_gets_a_longer_look() -> None:
    """The strongest signal has less of the picture than a weaker one, both little."""
    name = "800x600@60"
    room = Room([(name, 5.0, {3: (0.2, 0.05), 4: (0.1, 0.25), 6: (0.15, 0.0)})], high_hz=290e6)
    finder = Finder(room, {name: T[name]})
    screen = finder.sweep()[0]
    said: list[str] = []
    finder.log = said.append
    assert finder.survey(screen)
    assert screen.best.harmonic == 4 and screen.best.looked_s > 1
    assert any("longer look" in m for m in said)
    assert screen.sightings[3].power > screen.best.power


@pytest.mark.parametrize("through", [(7, 13, 17), (3, 6, 7)])
def test_a_screen_far_away_that_few_multiples_reach(through) -> None:
    """One clear tone is followed up at once; without one, the whole range is looked at."""
    name = "800x600@60"
    for only in (SOME, {name: T[name]}):
        room = Room([(name, -11.0, {h: (0.1, 0.5) for h in through})], high_hz=1000e6)
        first = Finder(room, only).another()
        assert first is not None and first.name == name and set(first.sightings) <= set(through)
        assert len(room.tuned) < 60


def test_a_picture_too_faint_for_a_short_look_counts_after_a_long_one() -> None:
    s = Sighting(7, 280e6, 0.0, 9.0, 8.0, detail=0.02, looked_s=7.0)
    screen = Screen("800x600@60", T["800x600@60"], 0.0, {7: s})
    assert screen.has_picture
    for s.detail, s.looked_s in ((0.02, 0.5), (0.005, 7.0), (0.0, 7.0)):
        assert not screen.has_picture


def test_a_faint_screen_waits_for_the_ones_near_by_but_not_for_ever() -> None:
    """A device without a picture is not looked at for long before every common mode had its turn."""
    room = Room([("1920x1080@60", -49.0, {2: (0.2, 0.0), 3: (0.2, 0.0)}),
                 ("800x600@60", 5.0, {9: (0.2, 1.0), 11: (0.2, 1.0), 12: (0.2, 1.0)})])
    finder = Finder(room, SOME)
    said: list[str] = []
    finder.log = said.append
    first = finder.another()
    assert first.name == "1920x1080@60" and finder.survey(first, hasty=True)
    assert not first.has_picture and not any("longer look" in m for m in said)
    second = finder.another(pause=True)
    assert second.name == "800x600@60" and finder.survey(second, hasty=True) and second.has_picture
    assert finder.another(pause=True) is None and finder.unfinished
    finder.closer(first)
    assert not first.has_picture and any("longer look" in m for m in said)


def test_a_faint_picture_is_averaged_longer() -> None:
    assert [auto.average_for(d) for d in (None, 0.02, 0.2, 0.4, 50.0)] == [30, 120, 120, 30, 30]
    assert [auto.average_for(d, 16e6) for d in (None, 0.1, 0.47, 50.0)] == [30, 120, 120, 30]


@pytest.mark.parametrize("other, wanted, clear", [
    ((0.15, 0.3), (0.12, 1.0), False),       # both faint: the clearer one, not the first
    ((0.2, 0.3), (0.4, 1.0), True),          # close by: no longer look needed
    ((0.3, 0.0), (0.12, 0.6), False),        # a strong one that shows nothing
])
def test_the_first_screen_found_does_not_win_by_being_first(other, wanted, clear) -> None:
    room = Room([("1920x1080@60", -49.0, {2: other, 3: other}),
                 ("800x600@60", -11.0, {9: wanted, 11: wanted, 12: wanted})])
    said: list[str] = []
    finder = Finder(room, SOME)
    finder.log = said.append
    screens, chosen = auto.nearest(finder, said.append)
    found = [m for m in said if "found" in m]
    assert "1920x1080" in found[0]
    assert chosen and [s.name for s in screens] == ["800x600@60"]
    assert clear != any("longer look" in m for m in said)


def test_a_picture_that_reads_well_opens_without_searching_on() -> None:
    """A dark page is fainter than a bright one, but clear within seconds all the same."""
    room = Room([("800x600@60", -11.0, {h: (0.2, 1.0) for h in (9, 11, 12)})])
    finder, said = Finder(room, SOME), []
    finder.log = said.append
    screens, chosen = auto.nearest(finder, said.append)
    assert chosen and 0.4 < screens[0].best.detail < 1.0
    assert not any("longer look" in m for m in said) and finder.unfinished
    assert not any(m.startswith("listening") for m in said[said.index(next(
        m for m in said if "found" in m)):])
    assert finder.last[0] is screens[0].best and room.freq_hz == screens[0].best.freq_hz


def test_luck_in_a_short_look_does_not_open_a_screen(monkeypatch) -> None:
    room = Room([("800x600@60", -11.0, {h: (0.12, 1.0) for h in (9, 11, 12)})])
    finder = Finder(room, SOME)
    s = finder.another()
    probe = finder._probe

    def lucky(*args):
        seen, x = probe(*args)
        if seen is not None:
            seen.detail += 0.5
        return seen, x
    monkeypatch.setattr(finder, "_probe", lucky)
    assert finder.survey(s, hasty=True)
    assert not finder.is_clear(s) and 0.05 < s.best.detail < 0.4


def test_a_short_look_that_came_out_low_gets_a_longer_one() -> None:
    room = Room([("800x600@60", -11.0, {h: (0.2, 1.0) for h in (9, 11, 12)})])
    finder, said = Finder(room, SOME), []
    s = finder.another()
    assert finder.survey(s, hasty=True)
    best = s.best
    for x in s.sightings.values():
        x.detail = 0.3 if x is best else 0.1
    finder.log = said.append
    assert finder.is_clear(s) and 0.4 < s.best.detail < 1.0
    assert sum("longer look" in m for m in said) == 1 and finder.last[0] is best


def test_a_fifth_multiple_only_wins_when_the_others_show_next_to_nothing() -> None:
    def at(h: int, detail: float) -> Sighting:
        return Sighting(h, h * 40e6, 0.0, 12.0, detail=detail)

    s = Screen("800x600@60", T["800x600@60"], 0.0, sightings={h: at(h, d) for h, d in (
        (5, 0.60), (8, 0.46), (17, 0.56))})
    assert s.best.harmonic == 17                  # as it was measured live: 200 MHz broke up
    s.sightings = {5: at(5, 0.9), 8: at(8, 0.05)}
    assert s.best.harmonic == 5


def test_rare_modes_wait_when_a_screen_is_there_without_a_clear_picture() -> None:
    """Better to show the one that was found than to search on for minutes."""
    room = Room([("800x600@60", 5.0, {7: (0.1, 0.0), 13: (0.1, 0.0)})], high_hz=1000e6)
    finder = Finder(room, {**SOME, "2560x1080@50-rb2": T["2560x1080@50-rb2"]})
    seen, looked = [], set()
    look = finder.look
    finder.look = lambda x, f, g, targets: looked.update(n for n, _ in targets) or look(x, f, g, targets)
    while (s := finder.another()) is not None:
        seen.append(s.name)
    assert seen == ["800x600@60"] and "2560x1080@50-rb2" not in looked


def test_a_search_goes_on_where_it_stopped() -> None:
    room = Room([("1280x720@60", 5.0, {2: (0.3, 1.0), 3: (0.3, 1.0)}),
                 ("800x600@60", -12.0, {9: (0.2, 1.0), 11: (0.2, 1.0), 12: (0.2, 1.0)})])
    finder = Finder(room, SOME)
    looked = []
    look = finder.look
    finder.look = lambda x, freq, *a: looked.append(freq) or look(x, freq, *a)
    first = finder.another()
    assert first is not None and finder.survey(first) and finder.unfinished
    names = {s.name for s in finder.more()}
    assert names == {"1280x720@60", "800x600@60"} and first in finder.screens
    some = len(looked)
    assert finder.unfinished
    assert {s.name for s in finder.more()} == names and not finder.unfinished
    assert some < len(looked) == len(set(looked))        # nowhere twice


def test_a_half_done_search_is_thrown_away_without_waiting_for_threads(monkeypatch) -> None:
    """Python may do that at any moment, and in the middle of another thread's start it hangs."""
    finder = Finder(Room([("800x600@60", -12.0, {3: (0.2, 1.0), 4: (0.12, 1.0)})], high_hz=250e6), SOME)
    assert finder.another() is not None and finder._going is not None
    joined = []
    monkeypatch.setattr(threading.Thread, "join", lambda *a: joined.append(a))
    finder._going.close()
    assert not joined


def test_a_mode_with_twice_the_lines_waits_for_the_other_reading() -> None:
    fast, slow = "1920x1080@120", "1920x1080@60"
    finder = Finder(None, {m: T[m] for m in (fast, slow)}, gain_db=0.0)
    at = 2 * T[slow].pixel_clock_hz
    twice = Screen(fast, T[fast], -4.0, {1: Sighting(1, at, 0.0, 13.6, 3.6)})
    once = Screen(slow, T[slow], -3.3, {2: Sighting(2, at, 200.0, 11.1, 6.9)})
    finder.screens = [twice, once]
    assert finder.confirmed() == [twice] and finder._undecided(twice)
    once.sightings[2].score = 6.0
    assert not finder._undecided(twice)


# ---- radios


def rtl_tcp(rate: float, seen: list) -> int:
    """A stand-in rtl_tcp: every byte pair says which command came last."""
    server = socket.create_server(("127.0.0.1", 0))

    def serve() -> None:
        c, _ = server.accept()
        c.sendall(b"RTL0" + bytes(8))
        c.setblocking(False)
        level, got = 1, b""
        while True:
            try:
                got += c.recv(4096)
            except BlockingIOError:
                pass
            except OSError:
                return
            while len(got) >= 5:
                code, value = got[0], int.from_bytes(got[1:5], "big")
                got = got[5:]
                seen.append((code, value))
                if code == 1:
                    level = value // 1_000_000
            c.setblocking(True)
            try:
                c.sendall(bytes([level]) * 5000)
            except OSError:
                return
            c.setblocking(False)

    threading.Thread(target=serve, daemon=True).start()
    return server.getsockname()[1]


def test_rtl_tcp_gives_only_samples_from_after_the_change() -> None:
    seen: list = []
    radio = RtlTcpRadio(1e6, address=f"127.0.0.1:{rtl_tcp(1e6, seen)}")
    # the stand-in is not paced and the system buffers a lot of it: skip well past that
    radio.settle_s = 8.0
    try:
        radio.tune(100e6, 40.0)
        assert set(radio.read(0.2)) == {100}
        radio.tune(120e6, 20.5)
        assert set(radio.read(0.2)) == {120}
        assert (4, 205) in seen and (2, 1_000_000) in seen
    finally:
        radio.close()


def test_a_slow_reader_is_told_what_it_missed() -> None:
    radio = Radio(1e6, backlog_s=0.2)
    count, full, room = [0], threading.Event(), threading.Event()

    def read(n: int) -> bytes:
        count[0] += 1
        if count[0] == 11:               # ten came while nobody listened, into room for four
            full.set()
            room.wait(5)
        return bytes([min(count[0], 255)]) * n

    threading.Thread(target=radio._pump, args=(read, 0), daemon=True).start()
    assert full.wait(5)
    chunks = radio.chunks(radio.block)
    assert [set(next(chunks)) for _ in range(4)] == [{1}, {2}, {3}, {4}]
    assert radio.last_gap_bytes == 0
    room.set()
    assert set(next(chunks)) == {11}
    assert radio.last_gap_bytes == 6 * radio.block
    radio.close()


def test_a_read_leaves_room_for_the_window() -> None:
    radio, count, idled = Radio(1e6), [0], [0]

    def read(n: int) -> bytes:
        time.sleep(n / 2 / radio.rate_sps)
        count[0] += 1
        return bytes([count[0] % 256]) * n

    def idle() -> None:
        idled[0] += 1
        if idled[0] > 20:
            raise InterruptedError

    radio.idle = idle
    threading.Thread(target=radio._pump, args=(read, 0), daemon=True).start()
    b = radio.read(0.3)
    assert len(b) == 600_000 and b == b"".join(bytes([b[0] + i]) * radio.block
                                               for i in range(len(b) // radio.block + 1))[:len(b)]
    assert idled[0] >= 5
    with pytest.raises(InterruptedError):
        radio.read(5.0)
    radio.close()


def test_recordings_stand_in_for_a_radio(tmp_path) -> None:
    f = tmp_path / "a.cu8"
    f.write_bytes(bytes(range(100)) * 1000)
    radio = Recordings(1e6, {200e6: f})
    radio.tune(200.1e6, 0)
    assert radio.freq_hz == 200e6 and radio.read(0.01)[:3] == b"\x00\x01\x02"
    radio.tune(300e6, 0)
    assert len(radio.read(0.01)) == 20000


def test_unknown_radio_is_named() -> None:
    with pytest.raises(ValueError, match="unknown radio"):
        open_radio("toaster")


def test_a_fixed_frequency_uses_the_radio_asked_for(monkeypatch) -> None:
    from types import SimpleNamespace as Args

    from rephos import cli
    from rephos.live import radio

    monkeypatch.setattr(radio, "find_radios", lambda: [radio.Found("hackrf", "HackRF One")])
    monkeypatch.setattr(cli.shutil, "which", lambda exe: None)
    assert cli._named_radio(Args(radio=None)) == "hackrf"
    assert cli._named_radio(Args(radio="rtl:1")) == "rtl:1"
    monkeypatch.setattr(cli.shutil, "which", lambda exe: exe)
    assert cli._named_radio(Args(radio=None)) is None           # rtl_sdr reads it, as ever
    assert cli._named_radio(Args(radio="hackrf")) == "hackrf"


@pytest.mark.parametrize("beside_hz", [0.0, 1.0, 5.0])
def test_a_phone_mast_beside_the_tone_is_not_a_picture(beside_hz) -> None:
    """892 MHz: the same narrow burst again and again, alike in both halves of the signal."""
    t, fs, r = T["1280x720@60"], 8e6, np.random.default_rng(1)
    n, period = np.arange(int(0.5 * fs)), int(0.01 * fs)
    burst = np.zeros(period, complex)
    burst[np.arange(-900, 900)] = r.normal(size=1800) + 1j * r.normal(size=1800)
    burst = np.fft.ifft(burst)
    burst[period // 10:] = 0
    burst *= 1 / np.sqrt((np.abs(burst) ** 2).mean())
    tone = -0.08 * fs
    x = r.normal(size=len(n)) + 1j * r.normal(size=len(n)) + 0.05 * np.exp(2j * np.pi * tone / fs * n)
    x += np.resize(burst, len(n)) * np.exp(2j * np.pi * (tone + 1.1e6 + beside_hz) / fs * n)
    s = Sighting(12, 12 * t.pixel_clock_hz - tone, tone, 9.0)
    detail, _ = scan.measure(x.astype(np.complex64), fs, s, Screen("1280x720@60", t, 0.0))
    assert abs(detail) < 0.2


@pytest.mark.parametrize("other,longer", [(0.38, True), (0.1, False)])
def test_two_bands_that_look_equally_good_are_compared(other, longer, monkeypatch) -> None:
    finder = Finder(Room([]), {"1280x720@60": T["1280x720@60"]})
    finder.radio.rate_sps = 16e6
    at = {h: Sighting(h, h * 74.25e6, -2e5, 9.0, detail=d) for h, d in ((8, 0.45), (4, other))}
    screen, looks = Screen("1280x720@60", T["1280x720@60"], 0.0, at), []

    def compare(screen, how) -> None:
        looks.append(how)
        at[4].detail, at[8].detail = 0.46, 0.34

    monkeypatch.setattr(finder, "_compare", compare)
    assert finder.is_clear(screen) and bool(looks) == longer
    assert screen.best.harmonic == (4 if longer else 8)
