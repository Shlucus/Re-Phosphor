"""The strip beside the live picture: a radio graph on top, the controls under it.

The graph has two parts. The upper one is live: the few MHz the radio hears right now, with the tone
the picture is locked on. The lower one is the whole range from bottom to top, with a bar at every
multiple of the screen's pixel clock, as long as its signal was strong when it was last measured. A
radio hears one of them at a time, so the others are not live. Click one to go there.

The strip only shows what it is told and collects what the user asks for: take() hands that over, and
whoever runs the radio acts on it. Everything is drawn once and then moved, a few times a second, so
it costs next to nothing on a small computer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.fft import fft

BINS = 1024                     # of the live graph
PIECES = 16                     # averaged for one look
AVERAGES_S = (1, 2, 3, 5, 10, 20, 30, 60, 120)
GAIN_STEP_DB = 4.0
CLEAR_S = 10.0                  # a picture that takes longer than this counts as weak

BACK, FIELD, LINE = "#101214", "#1a1d20", "#33383d"
TEXT, FAINT, OFF = "#e6e8ea", "#8f979e", "#50565c"
LOCKED, CLEAR, DIM = "#a5e10e", "#b4bcc4", "#5f676e"


@dataclass(frozen=True)
class Mark:
    """One multiple of the pixel clock."""

    harmonic: int
    freq_hz: float
    signal: float | None = None     # of its tone over the noise in dB; None: not measured
    clear_s: float | None = None    # averaging until its picture is clear; None: not measured


@dataclass(frozen=True)
class Tuning:
    """What the radio is doing. Told again whenever it changes."""

    freq_hz: float
    harmonic: int
    gain_db: float | None           # None: a recording, nothing to turn
    marks: Sequence[Mark] = ()
    low_hz: float = 100e6
    high_hz: float = 1000e6
    max_gain_db: float = 49.6
    longest_s: float = 30.0
    screens: Sequence[str] = ()
    screen: int = 0
    partial: bool = False           # the search stopped at the first screen: there may be more
    automatic: bool | None = None   # None: there is no automatic to go back to


@dataclass(frozen=True)
class Status:
    """How the picture is doing. Told with every picture."""

    locked: bool
    quality: float                  # 0..1
    seconds: float
    dropped_s: float
    rate_sps: float
    tone_hz: float                  # from the tuned frequency
    samples: np.ndarray = field(repr=False)     # the newest few, for the live graph


@dataclass(frozen=True)
class Request:
    """what: harmonic, gain, average, screen (value: its place in the list), automatic, search (for
    screens), measure (every multiple)"""

    what: str
    value: float = 0.0


def spectrum(x: np.ndarray) -> np.ndarray:
    """Power in dB from the lowest to the highest frequency in `x`, BINS values."""
    n = min(PIECES, len(x) // BINS)
    if n == 0:
        return np.zeros(BINS, np.float32)
    z = fft(x[:n * BINS].reshape(n, BINS) * np.hanning(BINS).astype(np.float32), axis=1)
    p = (z.real ** 2 + z.imag ** 2).mean(0)
    return np.fft.fftshift(10 * np.log10(p + 1e-12))


def step_average(now_s: float, up: bool) -> float:
    more = [a for a in AVERAGES_S if (a > now_s if up else a < now_s)]
    return float((more[0] if up else more[-1]) if more else now_s)


def beside(marks: Sequence[Mark], harmonic: int, up: bool) -> Mark | None:
    """The next mark above or below this one."""
    side = [m for m in marks if (m.harmonic > harmonic if up else m.harmonic < harmonic)]
    return min(side, key=lambda m: abs(m.harmonic - harmonic), default=None)


def about(m: Mark) -> str:
    text = f"{m.freq_hz / 1e6:.1f} MHz  \u00d7{m.harmonic}\n"
    if not m.signal:
        return text + ("not measured yet" if m.signal is None else "nothing heard here")
    text += f"signal {m.signal:.0f} dB"
    if m.clear_s is None:
        return text
    return text + (f", clear in {max(1, m.clear_s):.0f} s" if m.clear_s <= CLEAR_S
                   else ", weak picture")


class Sidebar:
    """Built by TkSink into its window. `save` is called for the picture button and returns what
    to tell the user."""

    def __init__(self, tk, root, save: Callable[[], str]) -> None:
        from tkinter import font

        self.root = root
        small = font.nametofont("TkDefaultFont").copy()
        small.configure(size=8)
        big = small.copy()
        big.configure(size=13, weight="bold")
        self.fonts = small, big                 # Tk forgets fonts nobody holds
        self.unit = small.measure("0")
        self.w = 27 * self.unit
        self.row = small.metrics("linespace")
        self.now: Tuning | None = None
        self.asked: Request | None = None
        self.level: np.ndarray | None = None
        self.floor = 0.0
        self.pointed: Mark | None = None
        self.visible = True

        self.frame = tk.Frame(root, background=BACK, padx=self.unit)
        self.head = tk.Label(self.frame, font=big, fg=TEXT, bg=BACK, anchor="w", text="Radio")
        self.head.pack(fill="x")
        self.live = tk.Canvas(self.frame, width=self.w, height=4 * self.row, bg=FIELD,
                              highlightthickness=0)
        self.live.pack()
        self.tone = self.live.create_line(0, 0, 0, 0, fill=LOCKED, state="hidden")
        self.curve = self.live.create_line(0, 0, 0, 0, fill=CLEAR)
        self.span = self._text(tk, "")

        # controls first from the bottom up: a low window takes room from the graph, not from them
        self.state = self._text(tk, "", side="bottom", lines=2)
        buttons = tk.Frame(self.frame, bg=BACK)
        buttons.pack(side="bottom", fill="x")
        self.search = self._button(tk, buttons, "Find screens", lambda: self.ask("search"))
        self._button(tk, buttons, "Save picture", lambda: self.say(save()))
        buttons = tk.Frame(self.frame, bg=BACK)
        buttons.pack(side="bottom", fill="x")
        self.auto = self._button(tk, buttons, "Automatic", lambda: self.ask("automatic"))
        self.measure = self._button(tk, buttons, "Measure all", lambda: self.ask("measure"))
        self.rows = {}
        for name in ("Average", "Gain", "Band", "Screen"):
            self.rows[name] = self._stepper(tk, name)
        self.hint = self._text(tk, "", side="bottom", lines=2)

        self.range = tk.Canvas(self.frame, width=self.w, height=8 * self.row, bg=FIELD,
                               highlightthickness=0)
        self.range.pack(fill="y", expand=True)
        self.range.bind("<Configure>", lambda _e: self._draw_range())
        self.range.bind("<Motion>", lambda e: self._point(e.y))
        self.range.bind("<Leave>", lambda _e: self._point(None))
        self.range.bind("<Button-1>", lambda e: self._click(e.y))
        for key, do in (("<Up>", lambda: self.step("Band", True)),
                        ("<Down>", lambda: self.step("Band", False)),
                        ("<plus>", lambda: self.step("Gain", True)),
                        ("<equal>", lambda: self.step("Gain", True)),
                        ("<minus>", lambda: self.step("Gain", False)),
                        ("<bracketright>", lambda: self.step("Average", True)),
                        ("<bracketleft>", lambda: self.step("Average", False)),
                        ("a", lambda: self.ask("automatic")),
                        ("<Tab>", self.toggle)):
            root.bind(key, lambda _e, do=do: do())
        self.frame.pack(side="right", fill="y")

    # -- building ---------------------------------------------------------------------------------

    def _text(self, tk, text: str, side: str = "top", lines: int = 1):
        label = tk.Label(self.frame, font=self.fonts[0], fg=FAINT, bg=BACK, anchor="nw",
                         justify="left", text=text, height=lines, wraplength=self.w)
        label.pack(side=side, fill="x")
        return label

    def _button(self, tk, parent, text: str, do: Callable[[], None], side: str = "left",
                fill: str = "x"):
        b = tk.Label(parent, text=text, font=self.fonts[0], fg=TEXT, bg=LINE, padx=self.unit // 2,
                     pady=2, cursor="hand2")
        b.pack(side=side, fill=fill, expand=side == "left", padx=1, pady=1)
        b.bind("<Button-1>", lambda _e: do())
        return b

    def _stepper(self, tk, name: str):
        row = tk.Frame(self.frame, bg=BACK)
        row.pack(side="bottom", fill="x")
        tk.Label(row, text=name, font=self.fonts[0], fg=FAINT, bg=BACK, width=7, anchor="w"
                 ).pack(side="left")
        less = self._button(tk, row, "\u2212", lambda: self.step(name, False), fill="none")
        value = tk.Label(row, font=self.fonts[0], fg=TEXT, bg=BACK)
        more = self._button(tk, row, "+", lambda: self.step(name, True), fill="none")
        less.pack_configure(expand=False)
        more.pack_configure(expand=False, side="right")
        value.pack(side="left", fill="x", expand=True)
        return less, value, more

    # -- what the user asks for -------------------------------------------------------------------

    def ask(self, what: str, value: float = 0.0) -> None:
        t = self.now
        if t is None and what == "search":       # nothing found yet: look again
            self.asked = Request(what)
        if t is None or what in ("automatic", "search", "measure", "screen") and t.automatic is None \
                or what in ("harmonic", "gain") and t.gain_db is None:
            return
        self.asked = Request(what, value)
        if what == "harmonic":
            self.say(f"going to band \u00d7{value:.0f}...")
        elif what != "average":
            self.say("one moment...")

    def take(self) -> Request | None:
        """What was asked for since the last time; only the newest wish counts."""
        asked, self.asked = self.asked, None
        return asked

    def step(self, name: str, up: bool) -> None:
        t = self.now
        if t is None:
            return
        if name == "Band":
            m = beside(t.marks, t.harmonic, up)
            if m:
                self.ask("harmonic", m.harmonic)
        elif name == "Gain" and t.gain_db is not None:
            g = min(t.max_gain_db, max(0.0, t.gain_db + (GAIN_STEP_DB if up else -GAIN_STEP_DB)))
            if g != t.gain_db:
                self.ask("gain", g)
        elif name == "Average":
            s = step_average(t.longest_s, up)
            if s != t.longest_s:
                self.ask("average", s)
        elif name == "Screen" and len(t.screens) > 1:
            self.ask("screen", (t.screen + (1 if up else -1)) % len(t.screens))

    def toggle(self) -> str:
        self.visible = not self.visible
        if self.visible:
            self.frame.pack(side="right", fill="y")
        else:
            self.frame.pack_forget()
        return "break"                           # Tab would move the focus too

    # -- what it is told --------------------------------------------------------------------------

    def say(self, text: str) -> None:
        self.state.configure(text=text)

    def looking(self, text: str, freq_hz: float) -> None:
        """While no picture is shown: what the finder does, and where."""
        self.say(text)
        self.range.delete("look")
        if freq_hz:
            y = self._y(freq_hz)
            self.range.create_line(0, y, self.w, y, fill=FAINT, tags="look")

    def tuned(self, t: Tuning) -> None:
        if self.now is None or t.freq_hz != self.now.freq_hz:
            self.level = None                    # another band: its graph starts afresh
        self.now = t
        self.head.configure(text=f"{t.freq_hz / 1e6:.2f} MHz")
        real = t.gain_db is not None
        many = t.automatic is not None and len(t.screens) > 1
        for name, text, on in (
                ("Screen", t.screens[t.screen] if t.screens else "-", many),
                ("Band", f"\u00d7{t.harmonic}", real and len(t.marks) > 1),
                ("Gain", f"{t.gain_db:.0f} dB" if real else "recording", real),
                ("Average", f"up to {t.longest_s:.0f} s", True)):
            less, value, more = self.rows[name]
            value.configure(text=text)
            for b in (less, more):
                b.configure(fg=TEXT if on else OFF)
        self.auto.configure(bg=LOCKED if t.automatic else LINE,
                            fg=BACK if t.automatic else OFF if t.automatic is None else TEXT)
        self.search.configure(text="More screens" if t.partial else "Find screens")
        for b in (self.search, self.measure):
            b.configure(fg=OFF if t.automatic is None else TEXT)
        self._draw_range()

    def status(self, s: Status) -> None:
        if not self.visible:
            return
        self.say(f"{'locked' if s.locked else 'searching'}, {100 * s.quality:.0f}% sure\n"
                 f"averaging {s.seconds:.1f} s, lost {s.dropped_s:.1f} s")
        new = spectrum(s.samples)
        self.level = new if self.level is None else self.level + 0.3 * (new - self.level)
        h = self.live.winfo_height()
        edge = np.linspace(0, BINS, self.w // 2 + 1).astype(int)[:-1]
        top = np.maximum.reduceat(self.level, edge)
        low = float(np.median(self.level)) - 6
        high = max(low + 20, float(top.max()) + 3)
        y = h - np.clip((top - low) / (high - low), 0, 1) * (h - 2)
        points = np.stack([2 * np.arange(len(y)) + 1, y], 1)
        self.live.coords(self.curve, *points.ravel().tolist())
        x = (s.tone_hz / s.rate_sps + 0.5) * self.w
        self.live.coords(self.tone, x, 0, x, h)
        self.live.itemconfigure(self.tone, state="normal", dash=() if s.locked else (2, 3))
        text = f"live, {s.rate_sps / 1e6:.1f} MHz wide"
        if self.span.cget("text") != text:
            self.span.configure(text=text)

    # -- the whole range --------------------------------------------------------------------------

    def _y(self, freq_hz: float) -> float:
        low, high = (self.now.low_hz, self.now.high_hz) if self.now else (100e6, 1000e6)
        h, pad = self.range.winfo_height(), self.row / 2
        return h - pad - (freq_hz - low) / (high - low) * (h - 2 * pad)

    def _draw_range(self) -> None:
        c, t = self.range, self.now
        c.delete("all")
        low, high = (t.low_hz, t.high_hz) if t else (100e6, 1000e6)
        left = 5 * self.unit
        step = next((s for s in (50e6, 100e6, 200e6, 500e6, 1e9)
                     if abs(self._y(s) - self._y(0)) > 1.6 * self.row), 2e9)
        for f in np.arange(np.ceil(low / step), high // step + 1) * step:
            c.create_text(left - self.unit, self._y(f), text=f"{f / 1e6:.0f}", anchor="e",
                          fill=FAINT, font=self.fonts[0])
        c.create_line(left, 0, left, c.winfo_height(), fill=LINE)
        if t is None:
            return
        most = max((m.signal or 0.0 for m in t.marks), default=0.0) or 1.0
        room = self.w - left - 2 * self.unit
        for m in t.marks:
            y, here = self._y(m.freq_hz), m.harmonic == t.harmonic
            end = left + (max(3.0, room * m.signal / most) if m.signal else 3)
            clear = m.clear_s is not None and m.clear_s <= CLEAR_S
            colour = LOCKED if here else CLEAR if clear else DIM if m.signal else OFF
            if here:
                c.create_rectangle(left + 1, y - 4, self.w, y + 4, fill=LINE, width=0)
            c.create_line(left + 1, y, end, y, fill=colour, width=5 if here else 3)
        if self.pointed in t.marks:
            y = self._y(self.pointed.freq_hz)
            c.create_rectangle(left, y - 4, self.w - 1, y + 4, outline=TEXT)
        self._tell()

    def _tell(self) -> None:
        """The line under the graph: the bar the mouse is on, or else what the colours mean."""
        t = self.now
        self.hint.configure(text=about(self.pointed) if self.pointed else
                            "" if t is None or not any(m.signal for m in t.marks) else
                            "light: clear picture\ndark: weak or not checked")

    def _nearest(self, y: float) -> Mark | None:
        if self.now is None:
            return None
        m = min(self.now.marks, key=lambda m: abs(self._y(m.freq_hz) - y), default=None)
        return m if m and abs(self._y(m.freq_hz) - y) < self.row else None

    def _point(self, y: float | None) -> None:
        m = None if y is None else self._nearest(y)
        if m != self.pointed:
            self.pointed = m
            self._draw_range()

    def _click(self, y: float) -> None:
        m = self._nearest(y)
        if m and m.harmonic != self.now.harmonic:
            self.ask("harmonic", m.harmonic)
