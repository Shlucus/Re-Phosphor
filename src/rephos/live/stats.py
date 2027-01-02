"""The thin bar along the top of the live window: how busy the computer is, and how clean the picture.

CPU, memory and GPU are those of the whole computer. They are read once a second from what the system
counts anyway, so no program is started for it. What a system doesn't tell is shown as such.

The detail is an estimate. How close a picture is to the real screen can only be measured when the real
screen is known, and here it never is. What is known is how strong the picture is against its noise."""

from __future__ import annotations

import ctypes
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from rephos.live.hung import Watcher

EVERY_S = 1.0
OLD_S = 3.0                     # a detail not told again for so long is no longer true
GB = 2 ** 30                    # as systems count memory
BACK, FAINT, TEXT = "#101214", "#8f979e", "#e6e8ea"
RED, AMBER = "#ff4d4d", "#f0b429"

SIGN_MS = 500                   # between two looks at whether the picture is live
WAITING_S = 1.5                 # with nothing new to show

Counts = tuple[float, float]    # busy and all, both counted since some start


def estimate(detail: float, seconds: float) -> float:
    """0..1, 1: no noise left. detail: power of the picture against its noise after one second. It is
    how alike the picture is to itself without noise, so blur, which it can't see, doesn't lower it."""
    d = max(0.0, detail * seconds)
    return math.sqrt(d / (1 + d))


def alike(a: np.ndarray, b: np.ndarray) -> float:
    """The same for single frames, measured: a and b show the same with different noise. How alike
    they are is the square of how alike each one is to the picture without noise."""
    a, b = a - a.mean(), b - b.mean()
    both = float(np.vdot(a, a) * np.vdot(b, b)) ** 0.5
    return math.sqrt(max(0.0, float(np.vdot(a, b)) / both)) if both else 0.0


def share(new: Counts | None, old: Counts | None) -> float | None:
    """Busy between two looks, 0..1."""
    if new is None or old is None or new[1] <= old[1]:
        return None
    return min(1.0, max(0.0, (new[0] - old[0]) / (new[1] - old[1])))


# -- processor and memory --------------------------------------------------------------------------

def cpu_counts(proc: Path = Path("/proc")) -> Counts | None:
    if sys.platform == "win32":
        idle, kernel, user = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
        if not ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, (idle, kernel, user))):
            return None
        every = kernel.value + user.value           # the kernel's time has the idle time in it
        return every - idle.value, every
    try:
        with open(proc / "stat") as f:
            v = [int(x) for x in f.readline().split()[1:9]]
    except (OSError, ValueError):
        return None
    return (sum(v) - v[3] - v[4], sum(v)) if len(v) > 4 else None       # idle, waiting for a disk


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                *((n, ctypes.c_uint64) for n in ("total", "free", "total_page", "free_page",
                                                 "total_virtual", "free_virtual", "extended"))]


def memory(proc: Path = Path("/proc")) -> tuple[float, float] | None:
    """Bytes in use and in all. What the system only keeps in case it is needed again is free."""
    if sys.platform == "win32":
        m = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return None
        return m.total - m.free, m.total
    found = {}
    try:
        with open(proc / "meminfo") as f:
            for line in f:
                name, _, rest = line.partition(":")
                if name in ("MemTotal", "MemAvailable"):
                    found[name] = 1024.0 * int(rest.split()[0])
                    if len(found) == 2:
                        return found["MemTotal"] - found["MemAvailable"], found["MemTotal"]
    except (OSError, ValueError, IndexError):
        pass
    return None


# -- graphics --------------------------------------------------------------------------------------

def _v3d(path: Path) -> Callable[[], float | None]:
    """Raspberry Pi: for every queue the time it was busy so far, in ns. The busiest one counts."""
    old: dict[str, Counts] = {}

    def read() -> float | None:
        most = None
        for line in path.read_text().splitlines():
            v = line.split()
            if len(v) != 4 or not v[1].isdigit():
                continue                             # the heading
            new = float(v[3]), float(v[1])
            s = share(new, old.get(v[0]))
            old[v[0]] = new
            if s is not None:
                most = max(s, most or 0.0)
        return most

    return read


def _amd(path: Path) -> Callable[[], float | None]:
    return lambda: int(path.read_text()) / 100


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def _nvidia() -> Callable[[], float | None] | None:
    """Through the library that comes with the driver."""
    try:
        lib = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
        card = ctypes.c_void_p()
        if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(card)):
            return None
    except (OSError, AttributeError):
        return None
    now = _Utilization()

    def read() -> float | None:
        if lib.nvmlDeviceGetUtilizationRates(card, ctypes.byref(now)):
            return None
        return now.gpu / 100

    return read


def gpu_reader(sys_drm: Path = Path("/sys/class/drm")) -> Callable[[], float | None] | None:
    """Reads how busy the graphics are, 0..1. None: this system doesn't tell without extra rights."""
    for name, make in (("gpu_stats", _v3d), ("gpu_busy_percent", _amd)):
        for path in sorted(sys_drm.glob(f"card[0-9]/device/{name}")):
            read = make(path)
            try:
                read()
            except (OSError, ValueError):
                continue
            return read
    return _nvidia()


def sign(since_s: float | None, late_s: float, recording: bool = False) -> tuple[str, str]:
    """What to say, and its colour. since_s: how long ago something new came on show, None: never."""
    if since_s is None:
        return "\u25cf Waiting", AMBER
    if since_s > WAITING_S:
        return f"\u25cf Waiting {since_s:.0f} s", AMBER
    if recording:
        return "\u25cf Recording", FAINT
    return f"\u25cf Live, {late_s:.1f} s behind", RED


# -- the bar ---------------------------------------------------------------------------------------

class StatsBar:
    """tick() as often as you like: it looks once a second, and only while it is shown."""

    def __init__(self, tk, root) -> None:
        from tkinter import font

        self.root = root
        self.font = font.nametofont("TkDefaultFont").copy()      # Tk forgets fonts nobody holds
        self.font.configure(size=8)
        self.frame = tk.Frame(root, bg=BACK)
        # first of all: is this live
        self.sign = tk.Label(self.frame, text="", font=self.font, fg=AMBER, bg=BACK, width=20,
                             anchor="w", padx=3, pady=0, bd=0)
        self.sign.pack(side="left")
        self.shown = 0.0                         # when something new came on show, 0: never
        self.late, self.recording = 0.0, False
        self.watcher: Watcher | None = None
        self.next_look = None
        self.values = {}
        for name, width in (("CPU", 6), ("Memory", 15), ("GPU", 13), ("Detail", 26)):
            for text, colour, w in ((name, FAINT, 0), ("-", TEXT, width)):
                label = tk.Label(self.frame, text=text, font=self.font, fg=colour, bg=BACK, width=w,
                                 anchor="w", padx=3, pady=0, bd=0)
                label.pack(side="left")
            self.values[name] = label
        self.on = False
        self.due = 0.0
        self.cpu: Counts | None = None
        self.gpu: Callable[[], float | None] | None = None
        self.looked = False                      # for a way to read the graphics
        self.detail: float | None = None
        self.told = 0.0

    def switch(self, on: bool) -> None:
        if on == self.on:
            return
        self.on = on
        if on:
            others = self.root.pack_slaves()
            self.frame.pack(side="top", fill="x", **({"before": others[0]} if others else {}))
            self.cpu, self.due = None, 0.0
            self._look()
        else:
            self.close()
            self.frame.pack_forget()

    def live(self, late_s: float, recording: bool = False) -> None:
        """Something new is on show, this long after the radio heard it."""
        self.shown, self.late, self.recording = time.monotonic(), late_s, recording

    def _look(self) -> None:
        """Live or not. Tk calls it, also while the user drags the window and nothing else runs: as long
        as it does, the window answers."""
        self.next_look = self.root.after(SIGN_MS, self._look)
        if self.watcher is None and self.sign.winfo_ismapped():
            self.watcher = Watcher(self.sign.winfo_id(), self.sign.winfo_width(),
                                   self.sign.winfo_height())
        drawn_over = self.watcher is not None and self.watcher.painted
        if self.watcher is not None:
            self.watcher.beat()
            self.watcher.painted = False
        text, colour = sign(time.monotonic() - self.shown if self.shown else None, self.late,
                            self.recording)
        if drawn_over or self.sign.cget("text") != text:
            self.sign.configure(text=text, fg=colour)

    def close(self) -> None:
        """Before the window goes, or while the bar is hidden."""
        if self.next_look is not None:
            self.root.after_cancel(self.next_look)
            self.next_look = None
        if self.watcher is not None:
            self.watcher.stop()
            self.watcher = None

    def clear(self, detail: float | None) -> None:
        """How clean the picture is, as estimate() has it; None: no picture that is sure."""
        self.detail, self.told = detail, time.monotonic()

    def tick(self) -> None:
        now = time.monotonic()
        if not self.on or now < self.due:
            return
        self.due = now + EVERY_S
        if not self.looked:
            self.gpu, self.looked = gpu_reader(), True
        new = cpu_counts()
        cpu, self.cpu = share(new, self.cpu), new
        used = memory()
        try:
            gpu = self.gpu() if self.gpu else None
        except (OSError, ValueError):
            gpu = None
        self._show("CPU", "-" if cpu is None else f"{100 * cpu:.0f} %")
        self._show("Memory", "not available" if used is None else
                   f"{used[0] / GB:.1f} of {used[1] / GB:.1f} GB")
        self._show("GPU", "not available" if self.gpu is None else
                   "-" if gpu is None else f"{100 * gpu:.0f} %")
        d = self.detail if now - self.told < OLD_S else None
        # never 1.00: some noise is always left
        self._show("Detail", "-" if d is None else f"~{min(d, 0.99):.2f} (estimate, 1 = no noise)")

    def _show(self, name: str, text: str) -> None:
        if self.values[name].cget("text") != text:
            self.values[name].configure(text=text)
