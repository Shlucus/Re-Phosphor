"""Radios that can change frequency while they run, for `rephos live` without a --freq.

They all look the same to the rest: tune(), then chunks() of interleaved uint8 I/Q, as rtl_sdr
writes them. A thread keeps the radio's own buffer empty. When the program falls behind, samples are
dropped here and counted, so whoever folds them can step over the hole.

  * RtlTcpRadio  - an RTL-SDR through rtl_tcp, started here or already running on another machine
  * HackRfRadio  - a HackRF through hackrf_transfer
  * SoapyRadio   - anything SoapySDR drives (Airspy, SDRplay, LimeSDR, USRP, ...)
  * Recordings   - .cu8 files, one per frequency, in place of a radio
"""

from __future__ import annotations

import itertools
import math
import os
import queue
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BLOCK_S = 0.05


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
    idle: Callable[[], None] | None = None      # called often while read() waits. May raise to stop it

    def __init__(self, rate_sps: float, backlog_s: float = 0.6) -> None:
        self.rate_sps = float(rate_sps)
        self.block = 2 * int(round(rate_sps * BLOCK_S))
        self.freq_hz = 0.0
        self.gain_db = 0.0
        self.last_gap_bytes = 0
        self.dropped_s = 0.0
        self.stopped = False            # no more samples will come
        self._queue: queue.Queue = queue.Queue(maxsize=max(2, round(backlog_s / BLOCK_S)))
        self._run = 0                   # goes up at every change: older blocks are thrown away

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

    def _pump(self, read: Callable[[int], bytes], run: int, skip: int = 0) -> None:
        """Body of the reader thread: blocks from read() into the queue until `run` is over."""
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


class _NamedPipe:
    """For Windows: a program told to write to `path` writes here. Its standard output is no good for
    samples: hackrf_transfer leaves it in text mode, where a 13 is slipped in before every 10, and
    it only holds a few kB, too little for 16 MS/s and up."""

    HOLDS = 4 << 20
    _made = itertools.count()

    def __init__(self) -> None:
        import _winapi

        self._api = _winapi
        self.path = rf"\\.\pipe\rephos-{os.getpid()}-{next(self._made)}"
        self._h = _winapi.CreateNamedPipe(
            self.path, _winapi.PIPE_ACCESS_INBOUND | _winapi.FILE_FLAG_FIRST_PIPE_INSTANCE
            | _winapi.FILE_FLAG_OVERLAPPED, _winapi.PIPE_WAIT, 1, 0, self.HOLDS, 0, 0)
        self._opened = _winapi.ConnectNamedPipe(self._h, overlapped=True)

    def wait(self, proc: subprocess.Popen) -> bool:
        """Until the program opened the pipe. False: it ended without."""
        events = [self._opened.event, int(proc._handle)]
        return self._api.WaitForMultipleObjects(events, False, self._api.INFINITE) == 0

    def read(self, n: int) -> bytes:
        try:
            job, _ = self._api.ReadFile(self._h, n, overlapped=True)
            job.GetOverlappedResult(True)
        except OSError:                          # the program ended
            return b""
        return job.getbuffer() or b""

    def close(self) -> None:
        self._opened.cancel()
        self._api.CloseHandle(self._h)


class HackRfRadio(Radio):
    low_hz, high_hz = 1e6, 6000e6
    max_gain_db = 80.0
    settle_s = 0.05                              # every frequency is a fresh start

    def __init__(self, rate_sps: float) -> None:
        super().__init__(rate_sps)
        exe = shutil.which("hackrf_transfer")
        if exe is None:
            raise FileNotFoundError("hackrf_transfer not found (apt install hackrf)")
        info = shutil.which("hackrf_info")
        if info and subprocess.run([info], capture_output=True).returncode != 0:
            raise ConnectionError("no HackRF found, or another program is using it")
        self.exe = exe
        self.proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None

    @staticmethod
    def gains(gain_db: float) -> tuple[int, int]:
        """(first stage, last stage) for a total: the first one up first, it adds least noise."""
        first = min(40, int(gain_db * 0.6) // 8 * 8)
        return first, int(min(62, max(0, gain_db - first))) // 2 * 2

    def _halt(self) -> None:
        self._run += 1
        _stop(self.proc)
        if self._reader is not None:
            self._reader.join()

    def tune(self, freq_hz: float, gain_db: float) -> None:
        self._halt()
        self.freq_hz, self.gain_db = float(freq_hz), float(gain_db)
        first, last = self.gains(gain_db)
        pipe = _NamedPipe() if sys.platform == "win32" else None
        try:
            proc = self.proc = subprocess.Popen(
                [self.exe, "-r", pipe.path if pipe else "-", "-f", str(int(freq_hz)),
                 "-s", str(int(self.rate_sps)), "-l", str(first), "-g", str(last), "-a", "0"],
                stdout=subprocess.DEVNULL if pipe else subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=0)
        except BaseException:
            if pipe:
                pipe.close()
            raise
        out = pipe or proc.stdout

        def read(n: int) -> bytes:               # signed to unsigned: turn the top bit
            return (np.frombuffer(_exactly(out.read, n), np.uint8) ^ 0x80).tobytes()

        def pump(run: int, skip: int) -> None:
            try:
                if pipe:
                    pipe.wait(proc)              # when it ended instead, read() says so
                self._pump(read, run, skip)
            finally:
                out.close()

        self._reader = threading.Thread(target=pump, daemon=True,
                                        args=(self._run, 2 * int(self.settle_s * self.rate_sps)))
        self._reader.start()

    def close(self) -> None:
        self._halt()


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


RATE_SPS = {"hackrf": 4e6}             # when none is given; every other radio 2.5e6


def rate_of(which: str) -> float:
    return RATE_SPS.get(which.partition(":")[0], 2.5e6)


def open_radio(which: str = "auto", rate_sps: float | None = None, device: int = 0,
               ppm: int = 0) -> Radio:
    """which: auto, rtl, rtl:NUMBER, rtl_tcp://host:port, hackrf, soapy or soapy:driver=..."""
    kind, _, rest = which.partition(":")
    if kind == "rtl_tcp":
        return RtlTcpRadio(rate_sps or 2.5e6, address=rest.lstrip("/"), ppm=ppm)
    makers = {"rtl": lambda: RtlTcpRadio(rate_sps or 2.5e6, device=int(rest or device), ppm=ppm),
              "hackrf": lambda: HackRfRadio(rate_sps or rate_of("hackrf")),
              "soapy": lambda: SoapyRadio(rate_sps or 2.5e6, rest)}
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
