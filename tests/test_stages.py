"""The live view's stages: work beside the window, single frames in even steps, and every new picture
shown as soon as it is there."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from test_clear import FREQ, FS, Keep, Source, leak

from rephos.cli import _every, build_parser
from rephos.live import LiveConfig, clear, run_clear
from rephos.live.lanes import Bell, Lane
from rephos.live.show import Playout


class Live(Source):
    realtime = True


class Timed(Keep):
    """A window that writes down when it was given a picture and when it could answer the user."""

    def __init__(self) -> None:
        super().__init__()
        self.at: list[float] = []
        self.polled: list[float] = []

    def show(self, g):
        self.at.append(time.monotonic())
        return super().show(g)

    def poll(self) -> bool:
        self.polled.append(time.monotonic())
        return True


def test_a_lane_works_beside_its_owner_and_passes_errors_on() -> None:
    bell = Bell()
    lane, go = Lane(bell), threading.Event()
    lane.run(lambda: go.wait(5) and threading.current_thread())
    assert not lane.idle and lane.take() is None
    go.set()
    while not lane.idle:
        bell.wait()
    assert lane.take() is not threading.current_thread()
    assert lane.take() is None                          # handed over once
    lane.run(lambda: 1 // 0)
    while not lane.idle:
        bell.wait()
    with pytest.raises(ZeroDivisionError):
        lane.take()
    lane.close()


def test_an_inline_lane_is_done_at_once() -> None:
    lane = Lane(Bell(), inline=True)
    lane.run(threading.current_thread)
    assert lane.idle and lane.take() is threading.current_thread()


def test_playout_spreads_a_burst_and_leaves_out_what_is_overtaken() -> None:
    p, frames = Playout(paced=True), [np.full(1, i) for i in range(6)]
    p.add(frames, since=1.0, until=1.1, now=5.0)        # six frames at once, as the radio sends them
    assert p.next(5.0)[0] is frames[0] and p.next(5.01) is None
    assert 0 < p.wait_s(5.01, most=1.0) < 0.01
    assert p.next(5.018)[0] is frames[1]
    assert p.next(5.07)[0] is frames[4]                 # a slow window goes on with the newest
    flat_out = Playout(paced=False)
    flat_out.add(frames, 1.0, 1.1, 5.0)
    assert [flat_out.next(5.0)[0] for _ in frames] == frames


def test_drawing_rests_while_the_averages_are_late() -> None:
    """uConsole: drawing 24 frames a second cost 1.5 % of the signal. A frame less is hardly seen."""
    p, frame = Playout(paced=True), np.zeros(1)

    def shown(begin: float, late: float) -> int:
        n = 0
        for i in range(60):                             # one second of signal
            sent = begin + i / 60
            p.add([frame], sent, sent + 1 / 60, sent + late)
            n += p.next(sent + late) is not None
        return n

    assert shown(0.0, 0.02) == 60
    assert 8 <= shown(1.0, 0.3) <= 12 and p.late        # some, so that the view never stands still
    p.add([frame], 2.0, 2.0, 2.3)
    assert p.wait_s(p.last, most=1.0) == pytest.approx(Playout.REST_S)
    p.clear()
    assert shown(2.0, 0.02) > 50 and not p.late


def test_every_new_picture_is_shown_at_once() -> None:
    """The averages change ten times a second. A fixed 0.25 s showed four of those."""
    keep = Timed()
    run_clear(LiveConfig(rate_sps=FS, refresh_s=0), Live(leak(5, 10)), [keep], FREQ, log=lambda m: None)
    gaps = np.diff(keep.at[len(keep.at) // 2:])
    assert len(gaps) > 10 and np.median(gaps) < 0.13, gaps


def test_the_window_answers_while_the_averages_are_slow(monkeypatch) -> None:
    beat = clear.ClearFolder._beat

    def slow(self, *a, **k):
        time.sleep(0.09)
        return beat(self, *a, **k)

    monkeypatch.setattr(clear.ClearFolder, "_beat", slow)
    keep = Timed()
    run_clear(LiveConfig(rate_sps=FS, refresh_s=0), Live(leak(4, 10)), [keep], FREQ, log=lambda m: None)
    gaps = np.diff(keep.polled[len(keep.polled) // 2:])
    assert np.percentile(gaps, 95) < 0.05, gaps.max()   # one thread for all: 0.1 s


class OnTime(Live):
    """Samples come when a radio would have sent them."""

    def chunks(self, nbytes):
        began = time.monotonic()
        for i, b in enumerate(super().chunks(nbytes)):
            time.sleep(max(0.0, began + (i + 1) * nbytes / 2 / FS - time.monotonic()))
            yield b


def test_the_window_rests_while_a_late_frame_is_drawn() -> None:
    """It asked without a pause whether the drawing was done, which held up all the other threads: a
    slow drawing then cost half a second of signal."""
    class Slow(Timed):
        def fit(self, grey):
            time.sleep(0.05)                            # three frames long
            return grey

        def show(self, g, fitted=None):
            return super().show(g)

    asked, wait_s = [], Playout.wait_s

    def count(self, now, most):
        asked.append(now)
        return wait_s(self, now, most)

    keep = Slow()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(Playout, "wait_s", count)
        run_clear(LiveConfig(rate_sps=FS), OnTime(leak(4, 10)), [keep], FREQ, max_s=0.05,
                  log=lambda m: None)
    assert len(keep.at) > 20
    assert len(asked) < 4 * 400, len(asked)             # it was tens of thousands


@pytest.mark.parametrize("words, files, want", [
    ([], False, 0.0), ([], True, 0.25), (["--no-window"], False, 0.25), (["--every", "1"], False, 1.0),
    (["--every", "0.5"], True, 0.5)])
def test_a_window_gets_every_picture_and_a_file_a_steady_rate(words, files, want) -> None:
    assert _every(build_parser().parse_args(["live", *words]), files) == want
