"""Radios that can change frequency while they run, for `rephos live` without a --freq.

They all look the same to the rest: tune(), then chunks() of interleaved uint8 I/Q, as rtl_sdr
writes them. A thread keeps the radio's own buffer empty. When the program falls behind, samples are
dropped here and counted, so whoever folds them can step over the hole.

  * RtlTcpRadio  - an RTL-SDR through rtl_tcp, started here or already running on another machine
  * HackRfRadio  - a HackRF through its own library, libhackrf
  * SoapyRadio   - anything SoapySDR drives (Airspy, SDRplay, LimeSDR, USRP, ...)
  * Recordings   - .cu8 files, one per frequency, in place of a radio
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import math
import queue
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import fft

BLOCK_S = 0.05
log = logging.getLogger(__name__)


SHARP = 300.0           # of stands_out(). Live: 640 to 15000, 10 to 260 when the oscillator shakes


def _looked_at(rate_sps: float) -> int:
    """Samples for stands_out(): about a thirtieth of a second."""
    return 1 << round(math.log2(rate_sps / 30))


def stands_out(b: bytes, rate_sps: float) -> float:
    """How far the sharpest line in the band stands out of what is around it. Anywhere near a computer
    there is always one."""
    n, side = _looked_at(rate_sps), 512
    x = np.frombuffer(b, np.uint8, 2 * (len(b) // 2)).astype(np.float32).view(np.complex64)
    if len(x) < n:
        return math.inf
    x = (x[:n] - x[:n].mean()) * np.hanning(n).astype(np.float32)
    z = fft(x, overwrite_x=True)
    power = (z.real ** 2 + z.imag ** 2)
    # up to its filter, without the lines it makes itself, in the middle and at a quarter of the rate:
    # they stay sharp when the oscillator shakes (live: 1241 at -4 MHz of 16 MS/s, and no other line)
    edge, off, own = int(0.38 * n), max(side, int(20e3 * n / rate_sps)), n // 4
    power = np.concatenate([power[off:own - off], power[own + off:edge],
                            power[-edge:-own - off], power[-own + off:-off]])
    power = power[:len(power) // side * side].reshape(-1, side)
    around = np.median(power, 1)
    return float((power.max(1) / np.maximum(around, 1e-9)).max()) if around.any() else math.inf


class RadioStopped(ConnectionError):
    """Unplugged, or its program ended. Not the same as hearing nothing."""

    def __init__(self) -> None:
        super().__init__("the radio stopped. Is it still plugged in?")


class Radio:
    """What the finder and the live view need. Subclasses fill in tune() and _start()."""

    realtime = True
    low_hz, high_hz = 24e6, 1766e6      # what it can tune to
    max_gain_db = 49.6
    settle_s = 0.1                      # signal that is still from before a change of frequency
    edge = 0.47                         # of the sample rate, either side: what its filter lets through
    start_gain_db: float | None = 40.0  # with --freq. None: as high as the signal lets it
    start_phase = False                 # which view the picture starts in
    clock_hz = 0.0                      # its own clock, if that is heard at every multiple: own_tones()
    idle: Callable[[], None] | None = None      # called often while read() waits. May raise to stop it

    def __init__(self, rate_sps: float, backlog_s: float = 0.6) -> None:
        self.rate_sps = float(rate_sps)
        self.block = 2 * int(round(rate_sps * BLOCK_S))
        self.freq_hz = 0.0
        self.gain_db = 0.0
        self.last_gap_bytes = 0
        self.dropped_s = 0.0
        self.stopped = False            # no more samples will come
        self.roughly = False            # the newest gap was timed by the computer's clock, not counted
        self.own_rate = False           # nobody asked for this rate: it may be lowered
        self._queue: queue.Queue = queue.Queue(maxsize=max(2, round(backlog_s / BLOCK_S)))
        self._run = 0                   # goes up at every change: older blocks are thrown away

    def own_tones(self, freq_hz: float) -> list[float]:
        """Where it hears itself when tuned to freq_hz, counted from there. Mostly no harm, but a screen
        whose pixel clock is a round number has its own tone right beside one: bars all over the page."""
        if not self.clock_hz:
            return []
        half = self.rate_sps / 2
        first, last = np.ceil((freq_hz - half) / self.clock_hz), (freq_hz + half) // self.clock_hz
        return [float(k * self.clock_hz - freq_hz) for k in np.arange(first, last + 1)]

    @classmethod
    def start_rate(cls) -> float:
        """Samples per second when the user says nothing."""
        return 2.5e6

    @classmethod
    def lower_rates(cls, rate_sps: float) -> tuple[float, ...]:
        """For a computer that can't follow: the next lower ones."""
        return ()

    def change_rate(self, rate_sps: float) -> None:
        """Before the next tune(). Only for radios with lower_rates()."""
        raise NotImplementedError

    def torn(self, many: int = 15) -> bool:
        """True when the radio itself lost signal at least so many times in the last 10 s, which
        no gap tells of. May be asked all the time."""
        return False

    def tune(self, freq_hz: float, gain_db: float) -> None:
        raise NotImplementedError

    can_hop = False                     # hop() keeps the stream going

    def hop(self, freq_hz: float) -> float:
        """Another frequency without stopping the stream: no sample is lost or left uncounted, so
        what is heard before and after shares one clock. Returns how many seconds of signal still
        come from before."""
        raise NotImplementedError

    def close(self) -> None:
        self._run += 1

    def _pump(self, read: Callable[[int], bytes], run: int, skip: int = 0,
              lost: Callable[[], int] = lambda: 0) -> None:
        """Body of the reader thread: blocks from read() into the queue until `run` is over. lost:
        bytes that went missing just before the block that read() gave last."""
        gap = 0
        while run == self._run:
            try:
                b = read(self.block)
            except OSError:
                b = b""
            if len(b) < self.block:
                if run == self._run:
                    self._put((run, 0, None))
                return
            if skip > 0:
                skip -= len(b)
                continue
            gap += lost()
            try:
                self._queue.put_nowait((run, gap, b))
                gap = 0
            except queue.Full:
                gap += len(b)

    def _put(self, item: tuple) -> None:
        while item[0] == self._run:
            try:
                self._queue.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def chunks(self, nbytes: int) -> Iterator[bytes]:
        """Unbroken pieces of exactly `nbytes`; last_gap_bytes were lost before each."""
        have, gap = bytearray(), 0
        run, self.stopped = self._run, False
        while True:
            r, lost, b = self._queue.get()
            if r != self._run:
                continue
            if r != run or lost:                 # retuned, or a hole: start the piece again
                gap = 0 if r != run else gap + len(have) + lost
                self.dropped_s += lost / 2 / self.rate_sps
                run, have = r, bytearray()
            if b is None:
                self.stopped = True
                return
            have += b
            while len(have) >= nbytes:
                self.last_gap_bytes, gap = gap, 0
                out = bytes(have[:nbytes])
                del have[:nbytes]
                yield out

    def read(self, seconds: float) -> bytes:
        """One unbroken stretch. RadioStopped when none comes, also after starting afresh."""
        n = 2 * int(round(self.rate_sps * seconds))
        b = self._read_once(n, seconds)
        if not b:
            self.tune(self.freq_hz, self.gain_db)
            b = self._read_once(n, seconds)
        if not b:
            raise RadioStopped
        return b

    def _read_once(self, n: int, seconds: float) -> bytes:
        if self.idle is None or not self.realtime:
            return next(self.chunks(n), b"")
        self.idle()
        parts = max(1, round(seconds / 0.05))
        have = bytearray()
        for b in self.chunks(2 * math.ceil(n / 2 / parts)):
            if self.last_gap_bytes:
                have = bytearray()
            have += b
            if len(have) >= n:
                return bytes(have[:n])
            self.idle()
        return b""


def _exactly(read: Callable[[int], bytes], n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        b = read(n - len(out))
        if not b:
            break
        out += b
    return bytes(out)


class RtlTcpRadio(Radio):
    """rtl_tcp has no password: keep it on this machine, or reach another one through a tunnel."""

    SILENT_S = 2.0      # rtl_tcp keeps the connection open for seconds after the stick was pulled

    def __init__(self, rate_sps: float, address: str | None = None, device: int = 0, ppm: int = 0,
                 wait_s: float = 8.0) -> None:
        super().__init__(rate_sps)
        self.proc: subprocess.Popen | None = None
        if address:
            host, _, port = address.rpartition(":")
            where = (host or "127.0.0.1", int(port))
        else:
            exe = shutil.which("rtl_tcp")
            if exe is None:
                raise FileNotFoundError("rtl_tcp not found (it comes with rtl_sdr: apt install rtl-sdr)")
            with socket.socket() as s:           # a port nobody uses
                s.bind(("127.0.0.1", 0))
                where = s.getsockname()
            self.proc = subprocess.Popen([exe, "-a", where[0], "-p", str(where[1]), "-d", str(device)],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        until = time.monotonic() + wait_s
        while True:
            try:
                self.sock = socket.create_connection(where, timeout=2)
                break
            except OSError as e:
                if self.proc is not None and self.proc.poll() is not None:
                    raise ConnectionError("no RTL-SDR found, or another program is using it") from e
                if time.monotonic() > until:
                    self.close()
                    raise ConnectionError(f"no answer from rtl_tcp at {where[0]}:{where[1]}") from e
                time.sleep(0.1)
        self.sock.settimeout(5)
        if _exactly(self.sock.recv, 12)[:4] != b"RTL0":
            self.close()
            raise ConnectionError(f"{where[0]}:{where[1]} is not rtl_tcp")
        self.sock.settimeout(self.SILENT_S)
        self._command(0x02, int(rate_sps))
        self._command(0x05, ppm)
        self._command(0x03, 1)                   # gain set by hand, not by the tuner
        self._reader: threading.Thread | None = None

    def _command(self, code: int, value: int) -> None:
        try:
            self.sock.sendall(struct.pack(">BI", code, value & 0xFFFFFFFF))
        except OSError as e:
            raise RadioStopped from e

    def tune(self, freq_hz: float, gain_db: float) -> None:
        self._run += 1
        if self._reader is not None:
            self._reader.join()                  # one reader at a time, or bytes get lost
        self.freq_hz, self.gain_db = float(freq_hz), float(gain_db)
        self._command(0x01, int(freq_hz))
        self._command(0x04, int(round(10 * gain_db)))
        self._reader = threading.Thread(
            target=self._pump, daemon=True,
            args=(lambda n: _exactly(self.sock.recv, n), self._run,
                  2 * int(self.settle_s * self.rate_sps)))
        self._reader.start()

    can_hop = True

    def hop(self, freq_hz: float) -> float:
        self.freq_hz = float(freq_hz)
        self._command(0x01, int(freq_hz))
        return self._queue.qsize() * BLOCK_S + self.settle_s

    def close(self) -> None:
        super().close()
        if hasattr(self, "sock"):
            self.sock.close()
        _stop(self.proc)


@lru_cache(1)
def _libhackrf() -> ctypes.CDLL:
    """The library that comes with the HackRF's tools: where the system keeps it, or beside them."""
    names = [ctypes.util.find_library(n) for n in ("hackrf", "hackrf-0", "libhackrf")]
    tool = shutil.which("hackrf_info")
    if tool:
        home = Path(tool).resolve().parent
        names += [*home.glob("*hackrf*.dll"), *home.glob("../lib/libhackrf.*")]
    for name in filter(None, names):
        try:
            lib = ctypes.CDLL(str(name))
            break
        except OSError:
            continue
    else:
        raise FileNotFoundError("libhackrf not found (it comes with the HackRF's tools: "
                                "apt install hackrf)")
    device = ctypes.c_void_p
    for call, *takes in (("init",), ("exit",), ("open", ctypes.POINTER(device)), ("close", device),
                         ("start_rx", device, device, device), ("stop_rx", device),
                         ("is_streaming", device), ("set_freq", device, ctypes.c_uint64),
                         ("set_sample_rate", device, ctypes.c_double),
                         ("set_lna_gain", device, ctypes.c_uint32),
                         ("set_vga_gain", device, ctypes.c_uint32),
                         ("set_amp_enable", device, ctypes.c_uint8),
                         ("set_antenna_enable", device, ctypes.c_uint8)):
        function = getattr(lib, "hackrf_" + call)
        function.argtypes, function.restype = takes, ctypes.c_int
    if hasattr(lib, "hackrf_get_m0_state"):             # since 2022
        lib.hackrf_get_m0_state.argtypes = device, ctypes.POINTER(_Board)
        lib.hackrf_get_m0_state.restype = ctypes.c_int
    return lib


class _Board(ctypes.Structure):
    """What the HackRF says of the small buffer it keeps samples in until the computer takes them."""

    _fields_ = [("requested_mode", ctypes.c_uint16), ("request_flag", ctypes.c_uint16),
                *((name, ctypes.c_uint32) for name in (
                    "active_mode", "written", "read", "overruns", "longest", "limit", "threshold",
                    "next_mode", "error"))]


class HackRfRadio(Radio):
    """The library calls back with the samples, and loses some when that takes long. So they go to a
    ring in C (_ring.c), which the reader thread empties when it gets to it."""

    low_hz, high_hz = 1e6, 6000e6
    max_gain_db = 80.0
    edge = 0.375
    start_gain_db = None
    start_phase = True                  # with this much bandwidth strength alone hides the letters
    clock_hz = 10e6                     # live, 320 MHz: 17 dB over the screen's tone, 834 Hz beside it
    LOOK_S = 0.1                        # the ring gets something every few milliseconds: nothing for so
                                        # long, and the stream may have broken off
    SILENT_S = 1.0                      # ... or something holds it up, though the library sees nothing
    GIVE_UP_S = 4.0
    START_HZ = 818e6                    # see _start()
    TRIES, BURST = 6, 15                # ... and _settle()
    OVERRUN_S = 0.5                     # between two looks at how the board's own buffer does
    TORN_S = 10.0
    RING_S = 0.5
    ON_THE_WAY = 262_144 + 32_768       # bytes: the one transfer that is being filled, and the board's
    TURN_S = 0.01                       # ... own buffer. Then the board sets its chips one by one

    def __init__(self, rate_sps: float) -> None:
        super().__init__(rate_sps)
        self._reader: threading.Thread | None = None
        try:
            from rephos.live import _ring
        except ImportError as e:
            raise FileNotFoundError("a HackRF needs the part of rephos that is written in C: install "
                                    "a C compiler, then rephos again") from e
        self._lib, self._callback, self._dev = _libhackrf(), _ring.CALLBACK, ctypes.c_void_p()
        self._new_ring = _ring.Ring
        self._lib.hackrf_init()
        if self._lib.hackrf_open(ctypes.byref(self._dev)):
            self._lib.hackrf_exit()
            raise ConnectionError("no HackRF found, or another program is using it")
        try:
            self._set_rate(rate_sps)
            self._do("set_amp_enable", 0)
            self._do("set_antenna_enable", 0)           # no voltage on the antenna
        except BaseException:
            self.close()
            raise

    @classmethod
    def start_rate(cls) -> float:
        """As wide as this computer can follow. Not 20e6: hardly sharper than 16e6, for a quarter more
        work."""
        from rephos.live.still import fold_load

        load = fold_load(16e6)
        return 16e6 if load < 0.125 else 8e6 if load < 0.25 else 4e6

    @classmethod
    def lower_rates(cls, rate_sps: float) -> tuple[float, ...]:
        return tuple(r for r in (16e6, 8e6, 4e6) if r < rate_sps)

    def torn(self, many: int = 15) -> bool:
        """The board's buffer holds a millisecond. When the computer leaves it alone for longer it runs
        over, and the picture jumps sideways from there on. Live: 3 times a second at 20 MS/s on a
        quick, idle computer, at 16 now and then a few, which the picture gets over."""
        now = time.monotonic()
        if now >= self._look and hasattr(self._lib, "hackrf_get_m0_state"):
            self._look, state = now + self.OVERRUN_S, _Board()
            if self._dev and not self._lib.hackrf_get_m0_state(self._dev, ctypes.byref(state)):
                if self._overruns is not None:
                    self._torn.append((now, max(0, state.overruns - self._overruns)))
                self._overruns = state.overruns
        return sum(more for t, more in self._torn if t > now - self.TORN_S) >= many

    def change_rate(self, rate_sps: float) -> None:
        self._halt()
        self._lib.hackrf_stop_rx(self._dev)
        self._set_rate(rate_sps)

    def _set_rate(self, rate_sps: float) -> None:
        self._look, self._overruns = 0.0, None
        self._torn: deque[tuple[float, int]] = deque(maxlen=int(self.TORN_S / self.OVERRUN_S))
        self.rate_sps = float(rate_sps)
        self.block = 2 * int(round(rate_sps * BLOCK_S))
        self.settle_s = self.ON_THE_WAY / 2 / rate_sps + self.TURN_S
        self._ring = self._new_ring(max(self.block, 2 * int(self.RING_S * rate_sps), 1 << 20))
        self._do("set_sample_rate", self.rate_sps)      # its filter follows, 3/4 as wide

    def _do(self, what: str, *values) -> None:
        if not self._dev or getattr(self._lib, "hackrf_" + what)(self._dev, *values):
            raise RadioStopped

    @staticmethod
    def gains(gain_db: float) -> tuple[int, int]:
        """(first stage, last stage) for a total. The first one as high as possible: it hides the
        noise of all that follows. In a HackRF Pro it has three steps only, whatever it is set to, so
        those are the ones used: 0, 24 (the same as 16) and 40 (the same as 32)."""
        first = 40 if gain_db >= 40 else 24 if gain_db >= 24 else 0
        return first, int(min(62, max(0, gain_db - first))) // 2 * 2

    def _halt(self) -> None:
        self._run += 1
        if self._reader is not None:
            self._reader.join()                  # one reader at a time

    def tune(self, freq_hz: float, gain_db: float) -> None:
        self._halt()
        self.freq_hz, self.gain_db = float(freq_hz), float(gain_db)
        first, last = self.gains(gain_db)
        self._do("set_lna_gain", first)
        self._do("set_vga_gain", last)
        if self._lib.hackrf_is_streaming(self._dev) != 1:       # not yet, or something broke it off
            self._start()
        self._do("set_freq", int(freq_hz))
        if not self._steady:
            self._settle()
        self._ring.clear()
        self._heard, self._hole = time.monotonic(), 0
        self._reader = threading.Thread(
            target=self._pump, daemon=True,
            args=(self._take, self._run, 2 * int(self.settle_s * self.rate_sps), self._lost))
        self._reader.start()

    def _start(self) -> None:
        """After a rest of 9 s or more, a HackRF Pro that is started on many frequencies below 600 MHz
        has an oscillator that shakes: as loud as ever, but every line smeared over 400 kHz, until it is
        tuned anew often enough. Started up here and then tuned it seldom does (live: 6 of 62
        times, started at 297 MHz nearly always), and never while it runs (240 tunings)."""
        self._steady = False
        self._lib.hackrf_stop_rx(self._dev)
        self._do("set_freq", int(self.START_HZ))
        self._ring.clear()
        self._do("start_rx", self._callback, self._ring.address)
        self._ring.take(2 * int(self.settle_s * self.rate_sps), 1.0)

    def _settle(self) -> None:
        """Tunes again until the oscillator is steady. Where nothing is heard that could tell, the next
        frequency has to."""
        skip, n = 2 * int(self.settle_s * self.rate_sps), 2 * _looked_at(self.rate_sps)
        for i in range(self.TRIES):
            self._ring.clear()
            b = self._ring.take(skip + n, 1.0)
            self._steady = bool(b) and stands_out(b[skip:], self.rate_sps) > SHARP
            if self._steady or not b:
                return
            if i == self.TRIES // 2:            # tuning alone doesn't always help
                self._start()
            for _ in range(self.BURST):
                self._do("set_freq", int(self.freq_hz))

    def _take(self, n: int) -> bytes:
        """The next n bytes. Now and then the stream breaks off, on some computers every few minutes.
        Then it is started again at once, and what was missed is counted: the picture can go on."""
        run, since, asked = self._run, time.monotonic(), None
        while run == self._run:
            b, now = self._ring.take(n, self.LOOK_S), time.monotonic()
            if b:
                if asked is not None:
                    log.info("the HackRF stopped (%s), going on after %.2f s", asked, now - self._heard)
                self._heard = now
                return b
            if now - since > self.GIVE_UP_S:
                break
            state = self._lib.hackrf_is_streaming(self._dev)
            if state != 1 or (asked is None and now - since > self.SILENT_S):
                asked = state
                self._lib.hackrf_stop_rx(self._dev)
                if self._lib.hackrf_start_rx(self._dev, self._callback, self._ring.address):
                    break
                self._ring.clear()
                self.roughly = True
                self._hole = 2 * round((time.monotonic() - self._heard) * self.rate_sps)
        return b""

    def _lost(self) -> int:
        """Bytes missed before those that _take() gave last."""
        hole, self._hole = self._hole, 0
        return hole + self._ring.lost

    can_hop = True

    def hop(self, freq_hz: float) -> float:
        self.freq_hz = float(freq_hz)
        try:
            self._do("set_freq", int(freq_hz))
        except RadioStopped:
            self._broke_off()
        return self._queue.qsize() * BLOCK_S + self._ring.held / 2 / self.rate_sps + self.settle_s

    def _broke_off(self) -> None:
        """The stream ends here, for whoever reads it: what can start it again is up to them."""
        self._halt()
        while not self._queue.empty():
            self._queue.get()
        self._queue.put((self._run, 0, None))

    def close(self) -> None:
        self._halt()
        if self._dev:
            self._lib.hackrf_stop_rx(self._dev)
            self._lib.hackrf_close(self._dev)
            self._lib.hackrf_exit()
            self._dev = ctypes.c_void_p()


class SoapyRadio(Radio):
    def __init__(self, rate_sps: float, device: str = "") -> None:
        super().__init__(rate_sps)
        try:
            import SoapySDR
        except ImportError as e:
            raise FileNotFoundError("SoapySDR's Python module not found "
                                    "(apt install python3-soapysdr)") from e
        self._lib = SoapySDR
        self.dev = SoapySDR.Device(device)
        self.dev.setSampleRate(SoapySDR.SOAPY_SDR_RX, 0, rate_sps)
        tunable = self.dev.getFrequencyRange(SoapySDR.SOAPY_SDR_RX, 0)
        self.low_hz = min(r.minimum() for r in tunable)
        self.high_hz = max(r.maximum() for r in tunable)
        self.max_gain_db = self.dev.getGainRange(SoapySDR.SOAPY_SDR_RX, 0).maximum()
        self.stream = self.dev.setupStream(SoapySDR.SOAPY_SDR_RX, SoapySDR.SOAPY_SDR_CS8)
        self.dev.activateStream(self.stream)
        self._reader: threading.Thread | None = None

    def _read(self, n: int) -> bytes:
        out, have = np.empty(n, np.int8), 0
        while have < n:
            got = self.dev.readStream(self.stream, [out[have:]], (n - have) // 2).ret
            if got == self._lib.SOAPY_SDR_OVERFLOW:
                continue
            if got <= 0:
                return b""
            have += 2 * got
        return (out.view(np.uint8) ^ 0x80).tobytes()

    def tune(self, freq_hz: float, gain_db: float) -> None:
        self._run += 1
        if self._reader is not None:
            self._reader.join()
        self.freq_hz, self.gain_db = float(freq_hz), float(gain_db)
        self.dev.setFrequency(self._lib.SOAPY_SDR_RX, 0, freq_hz)
        self.dev.setGain(self._lib.SOAPY_SDR_RX, 0, gain_db)
        self._reader = threading.Thread(target=self._pump, daemon=True,
                                        args=(self._read, self._run,
                                              2 * int(self.settle_s * self.rate_sps)))
        self._reader.start()

    can_hop = True

    def hop(self, freq_hz: float) -> float:
        self.freq_hz = float(freq_hz)
        self.dev.setFrequency(self._lib.SOAPY_SDR_RX, 0, freq_hz)
        return self._queue.qsize() * BLOCK_S + self.settle_s

    def close(self) -> None:
        self._run += 1
        if self._reader is not None:
            self._reader.join()
        self.dev.deactivateStream(self.stream)
        self.dev.closeStream(self.stream)


class Recordings(Radio):
    """{tuned frequency in Hz: .cu8 file}, from the start at every change of frequency.
    Frequencies nobody recorded give plain noise."""

    def __init__(self, rate_sps: float, files: dict[float, str | Path], realtime: bool = False) -> None:
        super().__init__(rate_sps)
        self.realtime = realtime
        self.files = {float(f): Path(p) for f, p in files.items()}
        self.low_hz = min(self.files) - 1e6
        self.high_hz = max(self.files) + 1e6
        self._at: dict[float, int] = {}
        self._rng = np.random.default_rng(0)

    def nearest(self, freq_hz: float) -> float | None:
        f = min(self.files, key=lambda f: abs(f - freq_hz))
        return f if abs(f - freq_hz) < 0.25 * self.rate_sps else None

    def tune(self, freq_hz: float, gain_db: float) -> None:
        f = self.nearest(freq_hz)
        self.freq_hz = float(freq_hz) if f is None else f
        self._at.pop(self.freq_hz, None)
        self.gain_db = float(gain_db)

    def chunks(self, nbytes: int) -> Iterator[bytes]:
        self.last_gap_bytes, self.stopped = 0, False
        while True:
            f = self.freq_hz
            if f not in self.files:
                yield np.clip(self._rng.normal(127.5, 12, nbytes), 0, 255).astype(np.uint8).tobytes()
                continue
            with self.files[f].open("rb") as h:
                h.seek(self._at.get(f, 0))
                b = h.read(nbytes)
            if len(b) < nbytes:
                if self._at.pop(f, 0) == 0:
                    self.stopped = True
                    return                       # shorter than one piece
                continue                         # from the start again
            self._at[f] = self._at.get(f, 0) + nbytes
            if self.realtime:
                time.sleep(nbytes / 2 / self.rate_sps)
            yield b


def _stop(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


@dataclass(frozen=True)
class Found:
    which: str                      # for open_radio()
    name: str                       # for the user


def _said(*command: str) -> str:
    """Everything a radio's own tool prints, "" when it is not installed or hangs."""
    exe = shutil.which(command[0])
    if exe is None:
        return ""
    try:
        done = subprocess.run([exe, *command[1:]], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (done.stdout + done.stderr).decode(errors="replace")


def find_radios() -> list[Found]:
    """The radios that are plugged in, without starting any of them."""
    out = []
    # a device that doesn't exist: rtl_test then lists those that do and leaves them alone
    for n, name in re.findall(r"^ +(\d+): +(.+?),? SN:", _said("rtl_test", "-d", "none"), re.M):
        out.append(Found(f"rtl:{n}", f"RTL-SDR ({name.strip(' ,')})" if name.strip(" ,") else "RTL-SDR"))
    said = _said("hackrf_info")
    if "Found HackRF" in said:
        board = re.search(r"^Board ID Number: \d+ \((.+)\)", said, re.M)
        out.append(Found("hackrf", board[1] if board and "HackRF" in board[1] else "HackRF"))
    try:
        import SoapySDR

        for d in map(dict, SoapySDR.Device.enumerate()):
            if d.get("driver") not in (None, "rtlsdr", "hackrf", "audio", "remote", "null"):
                serial = f",serial={d['serial']}" if d.get("serial") else ""
                out.append(Found(f"soapy:driver={d['driver']}{serial}", d.get("label") or d["driver"]))
    except Exception:                            # not installed, or one of its drivers fails
        pass
    return out


def kind_of(which: str) -> type[Radio]:
    """What is best for a radio differs from one kind to the next: see start_* there."""
    return HackRfRadio if which.partition(":")[0] == "hackrf" else Radio


def open_radio(which: str = "auto", rate_sps: float | None = None, device: int = 0,
               ppm: int = 0) -> Radio:
    """which: auto, rtl, rtl:NUMBER, rtl_tcp://host:port, hackrf, soapy or soapy:driver=..."""
    radio = _open(which, rate_sps, device, ppm)
    radio.own_rate = rate_sps is None
    return radio


def _open(which: str, rate_sps: float | None, device: int, ppm: int) -> Radio:
    kind, _, rest = which.partition(":")

    def rate(of: type[Radio] = Radio) -> float:
        return rate_sps or of.start_rate()

    if kind == "rtl_tcp":
        return RtlTcpRadio(rate(), address=rest.lstrip("/"), ppm=ppm)
    makers = {"rtl": lambda: RtlTcpRadio(rate(), device=int(rest or device), ppm=ppm),
              "hackrf": lambda: HackRfRadio(rate(HackRfRadio)),
              "soapy": lambda: SoapyRadio(rate(), rest)}
    if kind in makers:
        return makers[kind]()
    if kind != "auto":
        raise ValueError(f"unknown radio {which!r}: auto, rtl, rtl_tcp://host:port, hackrf or "
                         "soapy:driver=...")
    why = []
    for name, make in makers.items():
        try:
            return make()
        except Exception as e:                   # each library has its own ways to say no
            why.append(f"{name}: {e}")
    raise ConnectionError("no radio found. " + "; ".join(why))
