"""The pages before the first picture: which radio, what the search does, and the way to the picture."""

from __future__ import annotations

import gc
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_scan import Room

from rephos import cli
from rephos.live import radio, start
from rephos.live.radio import Found, find_radios
from rephos.live.scan import Finder
from rephos.live.sidebar import Request

RTL = "Found 2 device(s):\n  0:  Realtek, RTL2838UHIDIR, SN: 00000001\n  1:  , , SN: \n\nNo matching"
HACKRF = "Found HackRF\nIndex: 0\nSerial number: 1\nBoard ID Number: 2 (HackRF One)\nFirmware Version: 1"


def test_radios_are_read_from_what_their_tools_say(monkeypatch) -> None:
    said = {"rtl_test": RTL, "hackrf_info": HACKRF}
    monkeypatch.setattr(radio, "_said", lambda tool, *_: said.get(tool, ""))
    assert find_radios()[:3] == [Found("rtl:0", "RTL-SDR (Realtek, RTL2838UHIDIR)"),
                                 Found("rtl:1", "RTL-SDR"), Found("hackrf", "HackRF One")]
    said["hackrf_info"] = "hackrf_info version: 2023.01.1\nNo HackRF boards found."
    said["rtl_test"] = "No supported devices found."
    assert not [r for r in find_radios() if not r.which.startswith("soapy")]


def test_the_second_rtl_sdr_can_be_named(monkeypatch) -> None:
    seen = []

    def opened(rate, device, **kw):
        seen.append(device)
        return SimpleNamespace()

    monkeypatch.setattr(radio, "RtlTcpRadio", opened)
    radio.open_radio("rtl:1")
    radio.open_radio("rtl", device=2)
    assert seen == [1, 2]


def test_the_last_radio_is_remembered(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "new"))
    assert start.last_radio() == ""
    start.remember("hackrf")
    assert start.last_radio() == "hackrf"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "new" / "rephos" / "radio"))    # a file
    start.remember("rtl:0")                      # can't be written: no reason to stop
    assert start.last_radio() == ""


@pytest.fixture
def window(monkeypatch, tmp_path):
    pytest.importorskip("tkinter")
    pytest.importorskip("PIL.ImageTk")
    from rephos.live.io import TkSink

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    try:
        w = TkSink(400, 300, sidebar=True)
    except ConnectionError as e:                 # no display
        pytest.skip(str(e))
    yield w
    w.close()
    del w
    gc.collect()                                 # here, not on a thread of the next test: Tk breaks


def presses(window, do) -> None:
    """Calls do() about ten times a second while the window is alive, as a user would press keys."""
    def again() -> None:
        do()
        window.root.after(100, again)

    window.root.after(100, again)


def test_from_the_radio_to_the_search(window, monkeypatch) -> None:
    here = [Found("rtl:0", "RTL-SDR"), Found("hackrf", "HackRF One")]
    looks = []

    def find() -> list[Found]:
        assert threading.current_thread() is not threading.main_thread()
        looks.append(1)
        return here if len(looks) > 1 else []    # plugged in a little later

    monkeypatch.setattr(start, "AGAIN_S", 0.05)
    monkeypatch.setattr(start.Start.__init__, "__defaults__", (find,))
    start.remember("hackrf")
    tried = []

    def finder(args, which=None):
        tried.append(which)
        if len(tried) == 1:
            raise ConnectionError("another program is using it")
        return SimpleNamespace(radio=None)

    monkeypatch.setattr(cli, "_finder", finder)
    presses(window, lambda: window.start.picked and window.root.event_generate("<Return>"))
    window.root.focus_force()
    assert cli._start(window, SimpleNamespace(radio=None, recordings=None)).radio is None
    assert tried == ["hackrf", "hackrf"] and len(looks) == 3
    window.tell("looking at 240.2 MHz")
    window.tell("\nfound 800x600@60")
    window.poll()
    text = window.start.box.get("1.0", "end")
    assert "looking at 240.2 MHz\nfound 800x600@60\n" in text
    window.start.add([str(i) for i in range(2 * start.LINES)])
    assert int(window.start.box.index("end-1c").split(".")[0]) <= start.LINES + 1
    window.show(np.zeros((600, 50), np.uint8))   # the first picture
    assert window.start is None and window.poll()
    window.tell("later")                         # nobody reads that any more
    assert window.poll()


def test_closing_the_window_while_the_radio_starts_leaves_none_running(window, monkeypatch) -> None:
    closed = []

    def finder(args, which=None):
        time.sleep(0.3)
        return SimpleNamespace(radio=SimpleNamespace(close=lambda: closed.append(1)))

    monkeypatch.setattr(cli, "_finder", finder)
    window.root.after(50, window._closed)
    assert cli._start(window, SimpleNamespace(radio="rtl", recordings=None)) is None
    assert closed == [1]


def test_nothing_found_can_be_searched_again_from_there(window) -> None:
    from rephos.live.auto import run_auto
    from rephos.live.mode import known_timings

    window.welcome().loading("Looking for screens")
    seen = []

    def press() -> None:
        if window.start.retry.winfo_ismapped():
            seen.append(window.start.box.get("1.0", "end"))
            if len(seen) == 2:
                window._closed()
            else:
                window.start.retry.invoke()

    presses(window, press)
    name = "800x600@60"
    run_auto(Finder(Room([], high_hz=290e6), {name: known_timings()[name]}), [window])
    assert len(seen) == 2 and "no screen found" in seen[0]
    assert seen[1].count("looking for screens") == 2
    assert window.sidebar.asked is None or window.sidebar.asked == Request("search")


def test_the_dots_move_for_the_user_and_rest_during_the_search(window) -> None:
    def drawn(seconds: float) -> float:
        before, end = pages.art.moved, time.monotonic() + seconds
        while time.monotonic() < end:
            window.poll()
            time.sleep(0.01)
        return pages.art.moved - before

    window.root.geometry("900x500")
    pages = window.welcome()
    pages._new_page("Which radio?", wide=False)
    assert drawn(0.5) > 0.2 and pages.art.dots is not None
    pages.loading("Looking for screens")
    drawn(start.SYNC_S + 0.5)
    assert pages.art.job is None and drawn(0.2) == 0
    window.tell("looking at 240.2 MHz")
    assert drawn(0.3) > 0
    window.root.geometry("300x300")              # no room for them: gone, and no error
    drawn(start.STIR_S + 0.3)
    assert pages.art.place is None


def test_ctrl_c_ends_the_program_also_while_the_dots_are_drawn(window) -> None:
    pages = window.welcome()

    def pressed() -> None:
        raise KeyboardInterrupt

    pages.frame.after(1, pressed)
    with pytest.raises(KeyboardInterrupt):
        for _ in range(100):
            window.poll()
            time.sleep(0.01)
    assert window.poll()                         # said once
