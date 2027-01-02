"""The strip beside the live picture: a radio graph on top, the controls under it.

The graph has two parts. The upper one is live: the few MHz the radio hears right now, with the tone
the picture is locked on. The lower one is the whole range from bottom to top, with a bar at every
multiple of the screen's pixel clock, as long as its picture is clear, in an outline as long as its
signal is strong: a strong signal can carry no picture at all. A radio hears one of them at a time, so
the others are as they were when last measured, and dark once the signal has changed since. Click one
to go there.

The controls are on four tabs: Live for the radio, Picture for how the picture is shown, Manual for
values typed in by hand, Post for processing that costs time or computer power (rephos.live.options):
each has a switch, asks before it is turned on, and tells its pros and cons when its underlined name
is clicked. What is still to come is there, dark, and says so.

The strip only shows what it is told and collects what the user asks for: take() hands that over, and
whoever runs the radio acts on it. Everything is drawn once and then moved, a few times a second, so
it costs next to nothing on a small computer."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from rephos.live.look import Look
from rephos.live.mode import CLEAR as CLEAR_AT
from rephos.live.options import OPTIONS, SETTINGS, Option, Options, Setting, foldnet_missing

BINS = 1024                     # of the live graph
PIECES = 16                     # averaged for one look
OFF_S = 0.05                    # Average "Disabled": shorter than one update, so none is averaged
AVERAGES_S = (OFF_S, 1, 2, 3, 5, 10, 20, 30, 60, 120)
GAIN_STEP_DB = 4.0
LONGEST = "1920x1080@59.94 #2"     # name of a screen: there has to be room for it
HOLD_S = 3.0                    # an answer to the user stays that long
LEAST, MOST = 0.005, 10.0       # detail of the shortest and the longest bar

BY_NAME = {o.key: o.name for o in OPTIONS}

BACK, FIELD, LINE, OVER = "#101214", "#1a1d20", "#33383d", "#454b51"
TEXT, FAINT, OFF = "#e6e8ea", "#8f979e", "#50565c"
LOCKED, CLEAR, DIM = "#a5e10e", "#b4bcc4", "#5f676e"
ON_GREEN = "#000000"            # words on green


@dataclass(frozen=True)
class Mark:
    """One multiple of the pixel clock."""

    harmonic: int
    freq_hz: float
    signal: float | None = None     # of its tone over the noise in dB; None: not measured
    detail: float | None = None     # picture against noise after one second; None: not measured
    old: bool = False               # measured before the signal changed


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


# where a wish of the user's shows up in there
FIELDS = {"screen": "screen", "harmonic": "harmonic", "gain": "gain_db", "average": "longest_s"}
WISHES = {"Screen": "screen", "Band": "harmonic", "Gain": "gain", "Average": "average"}


@dataclass(frozen=True)
class Status:
    """How the picture is doing. Told with every picture."""

    locked: bool
    quality: float                  # 0..1
    seconds: float
    lost: float                     # share of the last seconds the computer was too slow for
    rate_sps: float
    tone_hz: float                  # from the tuned frequency
    samples: np.ndarray = field(repr=False)     # the newest few, for the live graph
    picture: bool | None = None     # more than chance is inside the frame; None: not known yet
    clean: float | None = None      # how free of noise it is, 0..1 (stats.estimate); None: not known


@dataclass(frozen=True)
class Request:
    """what: harmonic, gain, average, screen (value: its place in the list), automatic, search (for
    screens), measure (every multiple)"""

    what: str
    value: float = 0.0


def doing(s: Status) -> str:
    """The line at the bottom. A signal can be locked and carry no picture: an empty page, or a
    device that is no screen. How sure the frame around it is would then promise too much."""
    text = "searching" if not s.locked else "signal locked" if s.picture is None else \
        f"locked, {100 * s.quality:.0f}% sure" if s.picture else "signal locked, no picture yet"
    return f"{text}\naveraging {s.seconds:.1f} s, lost {100 * s.lost:.0f}%"


def spectrum(x: np.ndarray) -> np.ndarray:
    """Power in dB from the lowest to the highest frequency in `x`, BINS values."""
    n = min(PIECES, len(x) // BINS)
    if n == 0:
        return np.zeros(BINS, np.float32)
    z = np.fft.fft(x[:n * BINS].reshape(n, BINS) * np.hanning(BINS).astype(np.float32), axis=1)
    p = (z.real ** 2 + z.imag ** 2).mean(0)
    return np.fft.fftshift(10 * np.log10(p + 1e-12))


def average_text(s: float) -> str:
    """The Average row: how long the picture is averaged, or Disabled (each update alone)."""
    return "Disabled" if s < 1 else f"up to {s:.0f} s"


def step_average(now_s: float, up: bool) -> float:
    more = [a for a in AVERAGES_S if (a > now_s if up else a < now_s)]
    return float((more[0] if up else more[-1]) if more else now_s)


def beside(marks: Sequence[Mark], harmonic: int, up: bool) -> Mark | None:
    """The next mark above or below this one."""
    side = [m for m in marks if (m.harmonic > harmonic if up else m.harmonic < harmonic)]
    return min(side, key=lambda m: abs(m.harmonic - harmonic), default=None)


def length(detail: float | None) -> float:
    """Of the bar, 0..1: twice the detail is always the same step, as the eye takes it."""
    if detail is None or detail <= LEAST:
        return 0.0
    return min(1.0, float(np.log(detail / LEAST) / np.log(MOST / LEAST)))


def about(m: Mark) -> str:
    text = f"{m.freq_hz / 1e6:.1f} MHz  \u00d7{m.harmonic}\n"
    if m.detail is None and not m.signal:
        return text + ("not measured yet" if m.signal is None else "nothing heard here")
    parts = ["before"] if m.old else [f"signal {m.signal:.0f} dB"] if m.signal else []
    if m.detail is not None:
        parts.append(f"clear in {max(1, CLEAR_AT / m.detail):.0f} s" if length(m.detail) else
                     "no picture seen")
    return text + ", ".join(parts)


def _amount(v, st: Setting) -> str:
    """A setting's value as a person reads it: 0.4 with scale 100 is "40 %"."""
    v = v * st.scale
    text = f"{v:g}" if isinstance(v, float) else str(v)
    return f"{text} {st.unit}".strip()


class Sidebar:
    """Built by TkSink into its window. `save` is called for the picture button and returns what
    to tell the user, `paint` when the picture is to look different, `stats` when the bar on top is
    to be shown or hidden, `clean` with how free of noise the picture is."""

    def __init__(self, tk, root, save: Callable[[], str],
                 paint: Callable[[Look], None] = lambda look: None,
                 options: Options | None = None,
                 stats: Callable[[bool], None] = lambda on: None,
                 clean: Callable[[float | None], None] = lambda share: None) -> None:
        from tkinter import font

        self.tk, self.root, self.paint = tk, root, paint
        self.stats, self.clean = stats, clean
        small = font.nametofont("TkDefaultFont").copy()
        small.configure(size=8)
        big = small.copy()
        big.configure(size=13, weight="bold")
        bold = small.copy()
        bold.configure(weight="bold")           # dark on green: thin letters fade on small screens
        self.fonts = small, big, bold           # Tk forgets fonts nobody holds
        self.unit = small.measure("0")
        self.w = 27 * self.unit
        self.row = small.metrics("linespace")
        self.now: Tuning | None = None
        self.asked: Request | None = None
        self.wanted: Request | None = None      # shown already, though the radio isn't there yet
        self.was: float | None = None           # what it was when that was asked for
        self.level: np.ndarray | None = None
        self.floor = 0.0
        self.pointed: Mark | None = None
        self.visible = True
        self.look = Look()
        self.view_chosen = False                # strength or phase, by the user
        self.held = 0.0                         # until when the line at the bottom is taken
        self.options = options or Options()
        self.switches: dict[str, object] = {}
        self.popup = None                       # the one window open over the picture, if any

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
        self.holder = tk.Frame(self.frame, bg=BACK)
        self.tabs = tk.Frame(self.frame, bg=BACK)
        self.pages, self.heads, self.rows, self.fields = {}, {}, {}, {}
        for name, build in (("Live", self._live_page), ("Picture", self._picture_page),
                            ("Manual", self._manual_page), ("Post", self._post_page)):
            self.pages[name] = page = tk.Frame(self.holder, bg=BACK)
            self.heads[name] = self._button(self.tabs, name, lambda name=name: self.open(name))
            build(page, save)
        # as large as the largest page: the graph above must not jump from one to the other
        self.rows["Screen"][1].configure(text=LONGEST)
        root.update_idletasks()
        self.w = max(self.w, *(p.winfo_reqwidth() for p in self.pages.values()))
        self.live.configure(width=self.w)
        self.rows["Screen"][1].configure(text="")
        self.holder.configure(width=self.w, height=max(p.winfo_reqheight()
                                                       for p in self.pages.values()))
        self.holder.pack(side="bottom", fill="x")
        self.tabs.pack(side="bottom", fill="x", pady=(0, self.unit // 2))
        self.page = ""
        self.open("Live")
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
                        ("i", lambda: self.show_as(invert=not self.look.invert)),
                        ("h", lambda: self.show_as(heat=not self.look.heat)),
                        ("p", lambda: self.show_as(phase=not self.look.phase)),
                        ("s", self.switch_stats),
                        ("<Escape>", self.escape),
                        ("<Tab>", self.toggle)):
            root.bind(key, lambda _e, do=do: do())
        root.bind("<Button-1>", self._leave_field, add="+")
        self.frame.pack(side="right", fill="y")

    # -- building ---------------------------------------------------------------------------------

    def _text(self, tk, text: str, side: str = "top", lines: int = 1):
        label = tk.Label(self.frame, font=self.fonts[0], fg=FAINT, bg=BACK, anchor="nw",
                         justify="left", text=text, height=lines, wraplength=self.w)
        label.pack(side=side, fill="x")
        return label

    def _button(self, parent, text: str, do: Callable[[], None], wide: bool = True):
        b = self.tk.Label(parent, text=text, font=self.fonts[0], padx=self.unit // 2, pady=2,
                          cursor="hand2")
        self._paint(b)
        b.pack(side="left", fill="x" if wide else "none", expand=wide, padx=1, pady=1)
        b.bind("<Button-1>", lambda _e: do())
        b.bind("<Enter>", lambda _e: b.configure(state="active"))
        b.bind("<Leave>", lambda _e: b.configure(state="normal"))
        return b

    def _paint(self, b, on: bool = True, chosen: bool = False) -> None:
        """on: it does something now. chosen: it is what is set."""
        back, front = (LOCKED, ON_GREEN) if chosen else (LINE, TEXT if on else OFF)
        b.configure(bg=back, fg=front, activeforeground=front,
                    font=self.fonts[2] if chosen else self.fonts[0],
                    activebackground=OVER if on and not chosen else back)

    def _row(self, page, name: str = "", width: int = 10):
        row = self.tk.Frame(page, bg=BACK)
        row.pack(fill="x")
        if name:
            self.tk.Label(row, text=name, font=self.fonts[0], fg=FAINT, bg=BACK, width=width,
                          anchor="w"
                          ).pack(side="left")
        return row

    def _stepper(self, page, name: str, step: Callable[[bool], None], text: str = "",
                 width: int = 10):
        row = self._row(page, name, width)
        less = self._button(row, "\u2212", lambda: step(False), wide=False)
        value = self.tk.Label(row, font=self.fonts[0], fg=TEXT, bg=BACK, text=text, padx=0, bd=0)
        more = self._button(row, "+", lambda: step(True), wide=False)
        more.pack_configure(side="right")
        value.pack(side="left", fill="x", expand=True)
        self.rows[name] = less, value, more
        return less, value, more

    def _live_page(self, page, save: Callable[[], str]) -> None:
        for name in ("Screen", "Band", "Gain", "Average"):
            self._stepper(page, name, lambda up, name=name: self.step(name, up), width=7)
        row = self._row(page)
        self.auto = self._button(row, "Automatic", lambda: self.ask("automatic"))
        self.measure = self._button(row, "Measure all", lambda: self.ask("measure"))
        row = self._row(page)
        self.search = self._button(row, "Find screens", lambda: self.ask("search"))
        self._button(row, "Save picture", lambda: self.answer(save()))
        self.stats_shown = self._button(self._row(page, "Stats bar"), "", self.switch_stats)
        self._show_stats()

    def switch_stats(self) -> None:
        self.options.set("stats", not self.options.stats)
        self._show_stats()

    def _show_stats(self) -> None:
        on = self.options.stats
        self._paint(self.stats_shown, chosen=on)
        self.stats_shown.configure(text="On" if on else "Off")
        self.stats(on)

    def _picture_page(self, page, _save) -> None:
        row = self._row(page, "Signal")
        self.strength = self._button(row, "Strength", lambda: self.show_as(phase=False))
        self.phase = self._button(row, "Phase", lambda: self.show_as(phase=True))
        row = self._row(page, "Colors")
        self.grey = self._button(row, "Gray", lambda: self.show_as(heat=False))
        self.heat = self._button(row, "Heat", lambda: self.show_as(heat=True))
        real = self._button(row, "Real", lambda: None)
        self._later(real, "Real colors")
        for b in (self.grey, self.heat, real):
            b.configure(padx=1)                  # three in a row: with wide fonts they need the room
        self.invert = self._button(self._row(page, "Invert"), "Off",
                                   lambda: self.show_as(invert=not self.look.invert))
        for name in ("Brightness", "Contrast"):
            less, value, more = self._stepper(page, name, lambda up: None, "0")
            value.configure(fg=OFF)
            for b in (less, more):
                self._later(b, name)
        for name in ("Sharpen", "Less noise"):
            self._later(self._button(self._row(page, name), "Off", lambda: None), name)
        self.show_as()

    def _manual_page(self, page, _save) -> None:
        for name, unit in (("Frequency", "MHz"), ("Gain", "dB"), ("Average", "s"),
                           ("Screen", ""), ("Pixel clock", "MHz")):
            row = self._row(page, name)
            field = self.tk.Entry(row, font=self.fonts[0], fg=TEXT, bg=FIELD, width=8, relief="flat",
                                  insertbackground=TEXT, selectbackground=LOCKED,
                                  selectforeground=BACK, highlightthickness=1,
                                  highlightbackground=LINE, highlightcolor=LOCKED)
            # without the window's own keys: here "a" is a letter and Tab goes to the next field
            field.bindtags((str(field), "Entry", "all"))
            field.bind("<Escape>", lambda _e: self.root.focus_set())
            field.bind("<Return>", lambda _e: self.apply())
            if unit:
                self.tk.Label(row, text=unit, font=self.fonts[0], fg=FAINT, bg=BACK, width=4,
                              anchor="w").pack(side="right")
            field.pack(side="left", fill="x", expand=True, padx=1, pady=1)
            self.fields[name] = field
        row = self._row(page)
        self._button(row, "Use current", self.fill)
        self._paint(self._button(row, "Apply", self.apply), on=False)

    def _post_page(self, page, _save) -> None:
        self.tk.Label(page, text="Post-processing", font=self.fonts[0], fg=FAINT, bg=BACK,
                      anchor="w").pack(fill="x")
        named = self.fonts[0].copy()
        named.configure(underline=True)          # click it to read what it does
        self.fonts += (named,)
        for o in OPTIONS:
            row = self._row(page)
            name = self.tk.Label(row, text=o.name, font=self.fonts[-1], fg=TEXT, bg=BACK, anchor="w",
                                 cursor="hand2", width=16)
            name.pack(side="left")
            name.bind("<Button-1>", lambda _e, o=o: self.explain(o))
            b = self._button(row, "", lambda o=o: self.switch(o))
            self.switches[o.key] = b
            self._show_switch(o.key)
        row = self._row(page)
        self.join_now = self._button(row, "Join now", self.ask_join)
        self._button(row, "Advanced settings", self.show_advanced)

    def ask_join(self) -> None:
        """Join now: rounds of slice joining as soon as the page stands still."""
        if not self.options.join:
            self.answer("Turn on Slice joining first")
            return
        self.options.ask("join")
        self.answer("Joining starts as soon as the screen is still")

    def joining(self, text: str) -> None:
        """What slice joining is doing, on the Join now button: green while it waits or joins."""
        text = text or "Join now"
        if self.join_now.cget("text") != text:
            self.join_now.configure(text=text)
            busy = text not in ("Join now", "Join more")
            self._paint(self.join_now, chosen=busy)

    def show_advanced(self) -> None:
        """The finer settings of each option, changed as they are clicked and remembered."""
        self.close_popup()
        top = self.popup = self.tk.Toplevel(self.root, bg=BACK, padx=2 * self.unit, pady=self.unit)
        top.title("Advanced settings")
        top.transient(self.root)
        top.resizable(False, False)
        wide = 44 * self.unit
        self.tk.Label(top, text="Advanced settings", font=self.fonts[1], fg=TEXT, bg=BACK,
                      anchor="w").pack(fill="x")
        self.setting_shown: dict[str, object] = {}
        self.setting_steps: dict[str, tuple] = {}
        for o in OPTIONS:
            mine = [st for st in SETTINGS if st.of == o.key]
            if not mine:
                continue
            self.tk.Label(top, text=o.name, font=self.fonts[0], fg=LOCKED, bg=BACK, anchor="w"
                          ).pack(fill="x", pady=(self.unit // 2, 0))
            for st in mine:
                row = self.tk.Frame(top, bg=BACK)
                row.pack(fill="x")
                name = self.tk.Label(row, text=st.name, font=self.fonts[-1], fg=TEXT, bg=BACK,
                                     anchor="w", width=20, cursor="hand2")
                name.pack(side="left")
                name.bind("<Button-1>", lambda _e, st=st: self.answer(st.tell))
                if st.choices:
                    self.setting_shown[st.key] = [
                        self._button(row, c, lambda st=st, c=c: self.set_setting(st, c))
                        for c in st.choices]
                else:
                    less = self._button(row, "\u2212", lambda st=st: self.nudge(st, -1),
                                        wide=False)
                    shown = self.tk.Label(row, font=self.fonts[0], fg=TEXT, bg=FIELD, width=7)
                    shown.pack(side="left", padx=1)
                    self.setting_shown[st.key] = shown
                    more = self._button(row, "+", lambda st=st: self.nudge(st, 1), wide=False)
                    self.setting_steps[st.key] = (less, more)
                self._show_setting(st)
        self.tk.Label(top, text="Tap a name for details.", font=self.fonts[0],
                      fg=FAINT, bg=BACK, anchor="w", wraplength=wide).pack(fill="x",
                                                                          pady=(self.unit, 0))
        row = self.tk.Frame(top, bg=BACK)
        row.pack(fill="x", pady=(self.unit, 0))
        self.popup_buttons = [self._button(row, "Done", self.close_popup),
                              self._button(row, "Default", self.reset_settings)]
        self._paint(self.popup_buttons[0], chosen=True)
        top.bind("<Escape>", lambda _e: self.close_popup())
        top.protocol("WM_DELETE_WINDOW", self.close_popup)
        top.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - top.winfo_reqwidth()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - top.winfo_reqheight()) // 3
        top.geometry(f"+{max(0, x)}+{max(0, y)}")
        top.focus_set()

    def _live(self, st: Setting) -> bool:
        """Whether the setting does anything with the others as they are."""
        if not st.only:
            return True
        key, want = st.only.split("=")
        return str(getattr(self.options, key)) == want

    def _show_setting(self, st: Setting) -> None:
        v, shown = getattr(self.options, st.key), self.setting_shown.get(st.key)
        if shown is None:
            return
        if st.choices:
            for c, b in zip(st.choices, shown, strict=True):
                self._paint(b, chosen=c == v)
            return
        live = self._live(st)
        shown.configure(text=_amount(v, st), fg=TEXT if live else FAINT)
        for b in self.setting_steps.get(st.key, ()):
            self._paint(b, on=live)

    def _show_settings(self) -> None:
        for st in SETTINGS:
            self._show_setting(st)

    def set_setting(self, st: Setting, v) -> None:
        self.options.set(st.key, v)
        self._show_settings()                    # one setting can switch another on or off
        v = getattr(self.options, st.key)
        self.answer(f"{st.name}: {v if st.choices else _amount(v, st)}")

    def nudge(self, st: Setting, by: int) -> None:
        if not self._live(st):
            self.answer(st.tell)
            return
        self.set_setting(st, getattr(self.options, st.key) + by * st.step)

    def reset_settings(self) -> None:
        for st in SETTINGS:
            self.options.set(st.key, st.start)
        self._show_settings()
        self.answer("Advanced settings: back to default")

    def _show_switch(self, key: str) -> None:
        on = getattr(self.options, key)
        self._paint(self.switches[key], chosen=on)
        self.switches[key].configure(text="On" if on else "Off")

    def switch(self, o: Option) -> None:
        """Off at once; on only once the user has read what it costs."""
        if getattr(self.options, o.key):
            self._set(o.key, False)
            return
        missing = foldnet_missing() if o.key == "foldnet" else ""
        if missing:
            self.show_popup(o.name, [("", [missing])], [("OK", None)])
        elif o.warn:
            self.show_popup(o.name, [("", [o.warn])],
                            [("Turn on", lambda: self._set(o.key, True)), ("Cancel", None)])
        else:
            self._set(o.key, True)

    def _set(self, key: str, on: bool) -> None:
        self.options.set(key, on)
        self._show_switch(key)
        self.answer(f"{BY_NAME[key]}: {'on' if on else 'off'}")

    def explain(self, o: Option) -> None:
        self.show_popup(o.name, [("1. Pros", list(o.pros)), ("2. Cons", list(o.cons))],
                        [("OK", None)])

    def show_popup(self, title: str, parts: list[tuple[str, list[str]]],
                   buttons: list[tuple[str, Callable[[], None] | None]]) -> None:
        """A small window over the picture. parts: (heading, lines); buttons: (text, what it
        does), the first one green. Any button, Escape or closing it ends it."""
        self.close_popup()
        top = self.popup = self.tk.Toplevel(self.root, bg=BACK, padx=2 * self.unit, pady=self.unit)
        top.title(title)
        top.transient(self.root)
        top.resizable(False, False)
        wide = 44 * self.unit
        self.tk.Label(top, text=title, font=self.fonts[1], fg=TEXT, bg=BACK, anchor="w"
                      ).pack(fill="x")
        for head, lines in parts:
            if head:
                self.tk.Label(top, text=head, font=self.fonts[0], fg=LOCKED, bg=BACK, anchor="w"
                              ).pack(fill="x", pady=(self.unit // 2, 0))
            for line in lines:
                self.tk.Label(top, text=("\u2022 " if head else "") + line, font=self.fonts[0],
                              fg=TEXT, bg=BACK, anchor="w", justify="left", wraplength=wide
                              ).pack(fill="x")
        row = self.tk.Frame(top, bg=BACK)
        row.pack(fill="x", pady=(self.unit, 0))
        self.popup_buttons = []
        for i, (text, do) in enumerate(buttons):
            b = self._button(row, text, lambda do=do: self._answered(do))
            self._paint(b, chosen=i == 0)
            self.popup_buttons.append(b)
        top.bind("<Escape>", lambda _e: self.close_popup())
        top.protocol("WM_DELETE_WINDOW", self.close_popup)
        top.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - top.winfo_reqwidth()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - top.winfo_reqheight()) // 3
        top.geometry(f"+{max(0, x)}+{max(0, y)}")
        top.focus_set()

    def _answered(self, do: Callable[[], None] | None) -> None:
        self.close_popup()
        if do is not None:
            do()

    def close_popup(self) -> None:
        if self.popup is not None:
            self.popup.destroy()
            self.popup = None
            self.root.focus_set()

    def escape(self) -> None:
        """Closes the small window over the picture, and never the program."""
        if self.popup is not None:
            self.close_popup()
        else:
            self.answer("To close rephos: Ctrl+Q,\nor the X of the window")

    def _later(self, b, name: str) -> None:
        self._paint(b, on=False)
        b.bind("<Button-1>", lambda _e: self.answer(f"{name}: not built yet"))

    def _leave_field(self, event) -> None:
        """A click beside a field gives the keys back to the window."""
        if event.widget not in self.fields.values() and \
                str(self.root.tk.call("focus")) in map(str, self.fields.values()):
            self.root.focus_set()

    # -- the tabs ---------------------------------------------------------------------------------

    def open(self, name: str) -> None:
        if name == self.page:
            return
        if self.page:
            self.pages[self.page].place_forget()
            self._paint(self.heads[self.page])
            self.root.focus_set()
        self.page = name
        self._paint(self.heads[name], chosen=True)
        self.pages[name].place(relwidth=1, relheight=1)

    def show_as(self, **change: bool) -> None:
        """invert, heat, phase: what is not named stays as it is."""
        self.view_chosen |= "phase" in change
        look = replace(self.look, **change)
        self._paint(self.strength, chosen=not look.phase)
        self._paint(self.phase, chosen=look.phase)
        self._paint(self.grey, chosen=not look.heat)
        self._paint(self.heat, chosen=look.heat)
        self._paint(self.invert, chosen=look.invert)
        self.invert.configure(text="On" if look.invert else "Off")
        if look != self.look:
            self.look = look
            self.paint(look)

    def suggest(self, phase: bool) -> None:
        """The view that suits the radio. What the user chose stays."""
        if not self.view_chosen:
            self.show_as(phase=phase)
            self.view_chosen = False

    def fill(self) -> None:
        """What is set now into the fields, to change from there."""
        t = self.now
        if t is None:
            return
        for name, text in (("Frequency", f"{t.freq_hz / 1e6:.3f}"),
                           ("Gain", "" if t.gain_db is None else f"{t.gain_db:.1f}"),
                           ("Average", f"{t.longest_s:.0f}" if t.longest_s >= 1 else "0"),
                           ("Screen", t.screens[t.screen] if t.screens else ""),
                           ("Pixel clock", next((f"{m.freq_hz / m.harmonic / 1e6:.3f}"
                                                 for m in t.marks), ""))):
            self.fields[name].delete(0, "end")
            self.fields[name].insert(0, text)

    def apply(self) -> None:
        self.answer("Manual control: not built yet,\nnothing was changed")

    # -- what the user asks for -------------------------------------------------------------------

    def ask(self, what: str, value: float = 0.0) -> None:
        t = self.now
        if t is None and what == "search":       # nothing found yet: look again
            self.asked = Request(what)
        if t is None or what in ("automatic", "search", "measure", "screen") and t.automatic is None \
                or what in ("harmonic", "gain") and t.gain_db is None:
            return
        self.asked = Request(what, value)
        self.wanted, self.was = None, self._told(what)
        if self.was is not None:
            self.wanted = self.asked
            self._show_rows()
        if what == "harmonic":
            self.say(f"going to band \u00d7{value:.0f}...")
        elif what != "average":
            self.say("one moment...")

    def take(self) -> Request | None:
        """What was asked for since the last time; only the newest wish counts."""
        asked, self.asked = self.asked, None
        return asked

    def _told(self, what: str) -> float | None:
        """The value of a row as the radio has it."""
        return getattr(self.now, FIELDS[what]) if what in FIELDS else None

    def _value(self, what: str) -> float | None:
        """The same as the user wants it: three quick clicks are three steps."""
        return self.wanted.value if self.wanted and self.wanted.what == what else self._told(what)

    def step(self, name: str, up: bool) -> None:
        t = self.now
        if t is None:
            return
        now = self._value(WISHES[name])
        if name == "Band":
            m = beside(t.marks, now, up)
            if m:
                self.ask("harmonic", m.harmonic)
        elif name == "Gain" and t.gain_db is not None:
            g = min(t.max_gain_db, max(0.0, now + (GAIN_STEP_DB if up else -GAIN_STEP_DB)))
            if g != now:
                self.ask("gain", g)
        elif name == "Average":
            s = step_average(now, up)
            if s != now:
                self.ask("average", s)
        elif name == "Screen" and len(t.screens) > 1:
            self.ask("screen", (now + (1 if up else -1)) % len(t.screens))

    def toggle(self) -> str:
        self.visible = not self.visible
        if self.visible:
            self.frame.pack(side="right", fill="y")
        else:
            self.frame.pack_forget()
        return "break"                           # Tab would move the focus too

    # -- what it is told --------------------------------------------------------------------------

    def say(self, text: str) -> None:
        self.held = 0.0
        if self.state.cget("text") != text:
            self.state.configure(text=text)

    def answer(self, text: str) -> None:
        """Something the user should have time to read."""
        self.say(text)
        self.held = time.monotonic() + HOLD_S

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
        w = self.wanted
        if w and not (self.asked and self.asked.what == w.what) and self._told(w.what) != self.was:
            self.wanted = None                   # it is there
        self.head.configure(text=f"{t.freq_hz / 1e6:.2f} MHz")
        self._show_rows()
        self._paint(self.auto, t.automatic is not None, bool(t.automatic))
        self.search.configure(text="More screens" if t.partial else "Find screens")
        for b in (self.search, self.measure):
            self._paint(b, t.automatic is not None)
        self._draw_range()

    def _show_rows(self) -> None:
        t = self.now
        if self.wanted:                          # as if the radio were there already
            t = replace(t, **{FIELDS[self.wanted.what]: self.wanted.value})
        real = t.gain_db is not None
        many = t.automatic is not None and len(t.screens) > 1
        for name, text, on in (
                ("Screen", t.screens[t.screen] if t.screens else "-", many),
                ("Band", f"\u00d7{t.harmonic}", real and len(t.marks) > 1),
                ("Gain", f"{t.gain_db:.0f} dB" if real else "recording", real),
                ("Average", average_text(t.longest_s), True)):
            less, value, more = self.rows[name]
            value.configure(text=text)
            for b in (less, more):
                self._paint(b, on)

    def status(self, s: Status) -> None:
        self.clean(s.clean)                      # the bar on top stays when the strip is hidden
        if not self.visible:
            return
        if time.monotonic() > self.held:
            self.say(doing(s))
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
            if here:
                c.create_rectangle(left + 1, y - 4, self.w, y + 4, fill=LINE, width=0)
            if m.signal:
                c.create_rectangle(left + 1, y - 2, left + max(4.0, room * m.signal / most), y + 2,
                                   outline=LOCKED if here else OFF)
            elif m.signal is None and m.detail is None or here:
                c.create_rectangle(left + 2, y - 1, left + 4, y + 1, width=0,
                                   fill=LOCKED if here else OFF)
            if length(m.detail):
                c.create_line(left + 1, y, left + 1 + max(3.0, room * length(m.detail)), y, width=5,
                              fill=DIM if m.old else LOCKED if here else CLEAR)
        if self.pointed in t.marks:
            y = self._y(self.pointed.freq_hz)
            c.create_rectangle(left, y - 4, self.w - 1, y + 4, outline=TEXT)
        self._tell()

    def _tell(self) -> None:
        """The line under the graph: the bar the mouse is on, or else what the colours mean."""
        t = self.now
        self.hint.configure(text=about(self.pointed) if self.pointed else
                            "" if t is None or not any(m.signal or m.detail for m in t.marks) else
                            "bar: how clear the picture is\noutline: how strong the signal")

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
        if m and m.harmonic != self._value("harmonic"):
            self.ask("harmonic", m.harmonic)
