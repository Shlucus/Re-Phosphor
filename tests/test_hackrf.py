"""The HackRF's driver, on a library that stands in for the real one (fake_hackrf.c)."""

import ctypes
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from rephos.live import radio, still
from rephos.live.auto import steady
from rephos.live.look import Look
from rephos.live.radio import HackRfRadio, Radio, RadioStopped, kind_of, open_radio
from rephos.live.scan import known_timings, plan, tune_clear
from rephos.live.show import Sinks
from rephos.live.sidebar import Sidebar

_ring = pytest.importorskip("rephos.live._ring")


@pytest.fixture(scope="module")
def library(tmp_path_factory) -> ctypes.CDLL:
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    out = tmp_path_factory.mktemp("fake") / "libhackrf.so"
    made = subprocess.run([cc, "-shared", "-fPIC", "-o", str(out), "-pthread",
                           str(Path(__file__).parent / "fake_hackrf.c")], capture_output=True)
    if made.returncode:
        pytest.skip("the stand-in only builds on Linux")
    return ctypes.CDLL(str(out))


@pytest.fixture
def board(library, monkeypatch):
    library.fake_plug_in()
    monkeypatch.setattr(radio.ctypes.util, "find_library",
                        lambda name: library._name if name == "hackrf" else None)
    radio._libhackrf.cache_clear()
    yield library
    radio._libhackrf.cache_clear()


def heard(b: bytes) -> set[int]:
    return set(np.unique(np.frombuffer(b, np.uint8)).tolist())


def test_retunes_without_starting_again_and_gives_nothing_from_before(board) -> None:
    r = open_radio("hackrf", 4e6)
    try:
        for mhz in (100, 101, 102):
            r.tune(mhz * 1e6, 64)
            assert heard(r.read(0.12)) == {mhz}
        assert [board.fake_state(i) for i in range(6)] == [40, 24, 0, 0, 1, 1]
    finally:
        r.close()
    assert board.fake_state(4) == 0                             # let go of


@pytest.mark.parametrize("rate", (4e6, 16e6))
def test_a_hop_says_how_much_is_still_from_before(board, rate) -> None:
    r = HackRfRadio(rate)
    try:
        r.tune(100e6, 40)
        chunks = r.chunks(r.block)
        for _ in range(3):
            next(chunks)
        time.sleep(0.13)                                        # some of it waits
        skip = r.hop(103e6)
        assert skip < 0.4
        late = 0.0
        while late < skip:
            next(chunks)
            assert r.last_gap_bytes == 0                        # one unbroken stream
            late += radio.BLOCK_S
        assert all(heard(next(chunks)) == {103} for _ in range(3))
    finally:
        r.close()


def test_the_rate_can_be_lowered_on_the_way(board) -> None:
    assert HackRfRadio.lower_rates(16e6) == (8e6, 4e6) and Radio.lower_rates(2.5e6) == ()
    r = open_radio("hackrf", 16e6)
    try:
        assert not r.own_rate                                   # the user said so
        r.tune(100e6, 40)
        r.read(0.1)
        r.change_rate(8e6)
        r.tune(101e6, 40)
        t = time.monotonic()
        assert heard(r.read(0.5)) == {101} and r.block == 2 * int(8e6 * radio.BLOCK_S)
        assert 0.4 < time.monotonic() - t < 1.2
    finally:
        r.close()


def test_a_rate_at_which_the_board_itself_loses_signal_is_not_used(board) -> None:
    assert ctypes.sizeof(radio._Board) == 40
    r, said = open_radio("hackrf", 20e6), []
    try:
        steady(r, said.append)
        assert r.rate_sps == 16e6 and len(said) == 1 and "20 MS/s" in said[0]
        r.tune(100e6, 40)
        r.read(0.1)
        assert not r.torn()
    finally:
        r.close()


def test_always_starts_where_its_oscillator_comes_up_right(board) -> None:
    r = HackRfRadio(8e6)
    try:
        r.tune(100e6, 40)
        assert board.fake_state(6) == 818 and heard(r.read(0.1)) == {100}
        r.change_rate(4e6)
        r.tune(101e6, 40)
        assert board.fake_state(5) == 2 and board.fake_state(6) == 818 and heard(r.read(0.1)) == {101}
    finally:
        r.close()


def test_tunes_again_while_its_oscillator_shakes(board) -> None:
    r = HackRfRadio(8e6)
    try:
        r.tune(18e6, 40)
        assert radio.stands_out(r.read(0.1), 8e6) > radio.SHARP
        began = time.monotonic()
        r.change_rate(4e6)
        r.tune(100e6, 40)                       # nothing here can tell
        assert heard(r.read(0.1)) == {100} and time.monotonic() - began < 1.5
    finally:
        r.close()


def test_a_pulled_plug_is_said(board) -> None:
    r = HackRfRadio(4e6)
    try:
        r.tune(100e6, 40)
        r.read(0.05)
        r.hop(13e6)
        with pytest.raises(RadioStopped):
            for _ in range(20):
                r.read(0.05)
    finally:
        r.close()


def test_a_busy_computer_is_no_pulled_plug(board, monkeypatch) -> None:
    monkeypatch.setattr(HackRfRadio, "LOOK_S", 0.02)
    r = HackRfRadio(4e6)
    try:
        r.tune(100e6, 40)
        chunks = r.chunks(r.block)
        next(chunks)
        r.hop(14e6)                                             # nothing for three times as long
        assert any(heard(next(chunks)) == {15} for _ in range(20)) and not r.stopped
    finally:
        r.close()


def test_a_stream_that_breaks_off_goes_on_and_the_hole_is_counted(board) -> None:
    r = HackRfRadio(4e6)
    try:
        r.tune(100e6, 40)
        chunks, t = r.chunks(r.block), None
        samples = 0
        for i in range(40):
            if i == 10:
                r.hop(16e6)
            b = next(chunks)
            t = t or time.monotonic()
            samples += (len(b) + r.last_gap_bytes) // 2 if i else 0
        assert heard(b) == {17} and board.fake_state(5) == 2 and not r.stopped
        assert 0.05 < r.dropped_s < 0.5
        assert abs(samples / 4e6 - (time.monotonic() - t)) < 0.15       # the clock goes on as if heard
    finally:
        r.close()


def test_a_hop_that_fails_ends_the_stream_and_nothing_else(board) -> None:
    r = HackRfRadio(4e6)
    try:
        r.tune(100e6, 40)
        chunks = r.chunks(r.block)
        next(chunks)
        board.hackrf_set_freq(None, 13_000_000)                 # somebody pulls the plug
        time.sleep(0.05)
        r.hop(103e6)
        assert len(list(chunks)) == 0 and r.stopped
    finally:
        r.close()


def test_none_there(board, library) -> None:
    r = HackRfRadio(4e6)
    r.tune(13e6, 40)
    time.sleep(0.1)
    r.close()
    with pytest.raises(ConnectionError, match="no HackRF found"):
        HackRfRadio(4e6)


def test_the_ring_keeps_every_byte_and_says_what_it_lost() -> None:
    class Transfer(ctypes.Structure):
        _fields_ = [("device", ctypes.c_void_p), ("buffer", ctypes.c_char_p), ("length", ctypes.c_int),
                    ("valid", ctypes.c_int), ("rx", ctypes.c_void_p), ("tx", ctypes.c_void_p)]

    ring = _ring.Ring(1000)
    call = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(_ring.CALLBACK)

    def send(b: bytes) -> None:
        t = Transfer(None, b, len(b), len(b), ring.address, None)
        assert call(ctypes.addressof(t)) == 0

    def signed(b: bytes) -> bytes:
        return bytes(v ^ 0x80 for v in b)

    data = np.random.default_rng(0).integers(0, 256, 5000, np.uint8).tobytes()
    out = b""
    for i in range(0, 5000, 400):                               # around the end, at every place
        send(signed(data[i:i + 400]))
        out += ring.take(min(400, 5000 - i), 1.0)
        assert ring.lost == 0
    assert out == data and ring.held == 0 and ring.take(1, 0.01) == b""
    for i in range(3):
        send(signed(bytes([i]) * 400))                          # the third does not fit
    assert ring.held == 400 and ring.take(400, 0.01) == bytes([2]) * 400 and ring.lost == 800
    send(signed(b"x" * 400))
    assert ring.take(400, 0.01) == b"x" * 400 and ring.lost == 0
    with pytest.raises(ValueError):
        ring.take(1001, 0.01)


def test_lost_bytes_are_counted_before_the_piece_that_follows() -> None:
    r = Radio(1000)
    lost = iter([0, 300, 0, 0])
    blocks = iter([b"a" * r.block, b"b" * r.block, b"c" * r.block, b""])
    r._pump(lambda n: next(blocks), 0, lost=lambda: next(lost))
    got = [(b[:1], r.last_gap_bytes) for b in r.chunks(r.block)]
    assert got == [(b"a", 0), (b"b", 300), (b"c", 0)] and r.dropped_s == 0.15


def test_gain_goes_to_the_first_stage_first_in_the_steps_it_has() -> None:
    assert [HackRfRadio.gains(g) for g in (-5, 0, 10, 24, 39, 40, 41.5, 64, 80, 200)] == [
        (0, 0), (0, 0), (0, 10), (24, 0), (24, 14), (40, 0), (40, 0), (40, 24), (40, 40), (40, 62)]


def test_each_radio_starts_its_own_way(monkeypatch) -> None:
    for which in ("rtl", "rtl:0", "rtl_tcp://host:1", "soapy:driver=airspy", "auto"):
        kind = kind_of(which)
        assert (kind.start_rate(), kind.start_gain_db, kind.start_phase) == (2.5e6, 40.0, False)
    kind = kind_of("hackrf")
    assert kind.start_gain_db is None and kind.start_phase
    for load, rate in ((0.06, 16e6), (0.2, 8e6), (0.4, 4e6)):
        monkeypatch.setattr(still, "fold_load", lambda fs, load=load: load)
        assert kind.start_rate() == rate


def test_the_gain_goes_down_until_nothing_is_cut_off() -> None:
    class Loud(Radio):
        def tune(self, freq_hz: float, gain_db: float) -> None:
            self.gain_db = gain_db

        def read(self, seconds: float) -> bytes:
            return bytes([255 if self.gain_db > 60 else 200]) * 1000

    assert tune_clear(Loud(1e6), 100e6, 80.0) == (bytes([200]) * 1000, 56.0)


def test_the_view_that_suits_the_radio_until_the_user_chooses() -> None:
    assert Sinks([], True).phase and not Sinks([]).phase         # also without a window

    class Plain:
        def _paint(self, *a, **k) -> None:
            pass

        def configure(self, **k) -> None:
            pass

        paint = _paint
        show_as, suggest = Sidebar.show_as, Sidebar.suggest

    bar = Plain()
    bar.strength = bar.phase = bar.grey = bar.heat = bar.invert = bar
    bar.look, bar.view_chosen = Look(), False
    window = type("Window", (), {"sidebar": bar})()
    assert Sinks([window], True).phase and not Sinks([window], False).phase     # another radio
    bar.show_as(heat=True)
    assert Sinks([window], True).phase
    bar.show_as(phase=False)
    assert not Sinks([window], True).phase


def test_the_search_keeps_to_what_the_radio_lets_through() -> None:
    timing = {"800x600@60": known_timings()["800x600@60"]}
    for hop in plan(timing, 16e6, 100e6, 1000e6, HackRfRadio.edge):
        for name, h in hop.targets:
            assert abs(h * timing[name].pixel_clock_hz - hop.freq_hz) < 0.375 * 16e6


@pytest.mark.parametrize("line_hz,steady", [(-4e6, False), (4e6, False), (1.03e6, True), (-3.9e6, True)])
def test_a_line_the_radio_makes_itself_says_nothing_about_its_oscillator(line_hz, steady) -> None:
    rate, n = 16e6, radio._looked_at(16e6)
    x = np.random.default_rng(1).normal(0, 9, (n, 2)) @ [1, 1j]
    x += 8 * np.exp(2j * np.pi * line_hz / rate * np.arange(n))
    b = np.clip(np.rint(np.c_[x.real, x.imag] + 127.5), 0, 255).astype(np.uint8).tobytes()
    assert (radio.stands_out(b, rate) > radio.SHARP) == steady
