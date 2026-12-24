"""What the window shows before there is a picture: which radio to use, then what the search is doing.

Both pages lie over the picture and the sidebar, and make way for them when the first picture comes."""

from __future__ import annotations

import os
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path

from rephos import LEGAL_NOTICE
from rephos.live import dither
from rephos.live.radio import Found, find_radios
from rephos.live.sidebar import BACK, CLEAR, FAINT, FIELD, LINE, LOCKED, OFF, TEXT

LINES = 500                     # kept in the text box
AGAIN_S = 2.0                   # between two looks for a radio while there is none
FRAME_MS = 80                   # of the dots
SYNC_S = 0.7                    # the name takes that long to fall into place
STIR_S = 0.6                    # the dots move that long for every line the search writes
GLOW_S = 1.2                    # and shine that long when it found something


def _memory() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "rephos" / "radio"


def last_radio() -> str:
    try:
        return _memory().read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""


def remember(which: str) -> None:
    path = _memory()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(which + "\n", encoding="utf-8")
    except OSError:
        pass                                     # next time nothing is picked beforehand


class Start:
    """poll: keeps the window alive, False once it is closed. again: called to search once more."""

    def __init__(self, tk, root, poll: Callable[[], bool], again: Callable[[], None],
                 find: Callable[[], list[Found]] = find_radios) -> None:
        from tkinter import font

        self.tk, self.root, self.poll, self.again, self.find = tk, root, poll, again, find
        self.small = font.nametofont("TkDefaultFont").copy()
        self.mono = font.nametofont("TkFixedFont").copy()
        self.mono.configure(size=9)
        self.frame = tk.Frame(root, bg=BACK, padx=24, pady=20)
        self.frame.place(relwidth=1, relheight=1)
        self.art = _Art(tk, self.frame)
        self.art.name.pack(anchor="w", pady=(4, 6))
        self.title = self._label(self.frame, TEXT)
        self.title.pack(anchor="w", pady=(2, 14))
        self.page = tk.Frame(self.frame, bg=BACK)
        self.frame.bind("<Configure>", lambda _e: self.art.stir())
        self.radios: list[Found] = []
        self.picked: Found | None = None
        self.box = None

    # -- building ---------------------------------------------------------------------------------

    def _label(self, parent, colour: str, text: str = ""):
        return self.tk.Label(parent, text=text, font=self.small, fg=colour, bg=BACK, justify="left",
                             anchor="w")

    def _button(self, parent, text: str, do: Callable[[], None], main: bool = False):
        b = self.tk.Button(parent, text=text, font=self.small, command=do, relief="flat", bd=0,
                           highlightthickness=1, highlightbackground=BACK, highlightcolor=TEXT,
                           padx=18, pady=5, cursor="hand2")
        self._paint(b, main)
        return b

    def _paint(self, b, main: bool, on: bool = True) -> None:
        back = LOCKED if main and on else LINE
        front = BACK if main and on else TEXT
        b.configure(bg=back, fg=front, activebackground=back, activeforeground=front,
                    disabledforeground=OFF, state="normal" if on else "disabled")

    def _new_page(self, title: str, wide: bool) -> None:
        """wide: the page needs the whole width, so the dots stay above it."""
        self.title.configure(text=title)
        self.page.destroy()
        self.box = None
        self.page = self.tk.Frame(self.frame, bg=BACK)
        self.page.pack(fill="both" if wide else "y", expand=True, anchor="w")
        self.art.show([self.title] if wide else [self.title, self.page], self.page if wide else None)

    # -- which radio ------------------------------------------------------------------------------

    def choose(self, problem: str = "") -> str | None:
        """Waits for the user. What to give open_radio(), or None when the window was closed.
        problem: why the last choice did not work."""
        tk = self.tk
        self._new_page("Which radio do you want to use?", wide=False)
        self.picked = None
        drop = tk.Menubutton(self.page, font=self.small, fg=TEXT, bg=FIELD, relief="flat", anchor="w",
                             activebackground=LINE, activeforeground=TEXT, disabledforeground=FAINT,
                             highlightthickness=1, highlightbackground=LINE, highlightcolor=LOCKED,
                             padx=10, pady=7, width=44, indicatoron=False, takefocus=True,
                             cursor="hand2")
        menu = tk.Menu(drop, tearoff=False, font=self.small, fg=TEXT, bg=FIELD, bd=0,
                       activebackground=LOCKED, activeforeground=BACK)
        drop.configure(menu=menu)
        drop.pack(anchor="w")
        arrow = tk.Label(drop, text="\u25be", font=self.small, fg=LOCKED, bg=FIELD, cursor="hand2")
        arrow.place(relx=1, rely=0.5, x=-10, anchor="e")
        arrow.bind("<Button-1>", lambda _e: self.radios and menu.tk_popup(
            drop.winfo_rootx(), drop.winfo_rooty() + drop.winfo_height()))
        said = self._label(self.page, FAINT, problem)
        said.pack(anchor="w", pady=(8, 12))
        buttons = tk.Frame(self.page, bg=BACK)
        buttons.pack(anchor="w")
        done: list[str] = []

        def go(_event=None) -> None:
            if self.picked:
                done[:] = [self.picked.which]

        following = self._button(buttons, "Next", go, main=True)
        following.pack(side="left")
        look = self._button(buttons, "Look again", lambda: start())
        look.pack(side="left", padx=8)
        notice = self._label(self.page, FAINT, LEGAL_NOTICE)
        notice.configure(wraplength=drop.winfo_reqwidth())
        notice.pack(side="bottom", anchor="w")
        self.root.bind("<Return>", go)
        following.focus_set()

        def pick(r: Found) -> None:
            self.picked = r
            drop.configure(text=r.name)
            self._paint(following, True)

        def listed(radios: list[Found]) -> None:
            before = self.picked.which if self.picked else last_radio()
            self.radios, self.picked = radios, None
            menu.delete(0, "end")
            for r in radios:
                menu.add_command(label=r.name, command=lambda r=r: pick(r))
            self._paint(look, False)
            if radios:
                drop.configure(state="normal")
                pick(next((r for r in radios if r.which == before), radios[0]))
                if not problem:
                    said.configure(text=f"{len(radios)} radios found" if len(radios) > 1 else
                                   "1 radio found")
            else:
                drop.configure(text="No radio found", state="disabled")
                said.configure(text="Plug one in: it shows up here by itself.")

        def start() -> None:
            nonlocal job, problem
            if job is None:
                if self.picked:                  # asked for by hand
                    problem = ""
                job = _Beside(self.find)
                self._paint(look, False, on=False)

        job: _Beside | None = None
        drop.configure(text="Looking for radios...", state="disabled")
        self._paint(following, True, on=False)
        start()
        due = 0.0
        while not done:
            if not self.poll():
                return None
            if job is not None and job.done():
                radios = job.result() or []
                job, due = None, time.monotonic() + AGAIN_S
                listed(radios)
            elif job is None and not self.radios and time.monotonic() > due:
                start()
            time.sleep(0.02)
        self.root.unbind("<Return>")
        return done[0]

    def wait(self, make: Callable):
        """Runs make() with the window alive, and hands on what it returns or raises."""
        job = _Beside(make)
        while not job.done():
            self.poll()
            time.sleep(0.02)
        return job.result()

    # -- what the search does ---------------------------------------------------------------------

    def loading(self, title: str) -> None:
        self._new_page(title, wide=True)
        self.retry = self._button(self.page, "Search again", self._again, main=True)
        self.box = self.tk.Text(self.page, font=self.mono, fg=CLEAR, bg=FIELD, relief="flat", bd=0,
                                padx=10, pady=8, highlightthickness=1, highlightbackground=LINE,
                                wrap="word", state="disabled", width=20, height=4, cursor="arrow")
        self.box.tag_configure("good", foreground=LOCKED)
        self.box.pack(side="top", fill="both", expand=True)

    def _again(self) -> None:
        self.retry.pack_forget()
        self.title.configure(text="Looking for screens")
        self.again()

    def add(self, lines: list[str]) -> None:
        if self.box is None:
            return
        self.box.configure(state="normal")
        for m in lines:
            good = m.startswith(("found", "showing"))
            self.box.insert("end", m + "\n", ("good",) if good else ())
            self.art.stir(glow=good)
        extra = int(self.box.index("end-1c").split(".")[0]) - LINES
        if extra > 0:
            self.box.delete("1.0", f"{extra + 1}.0")
        self.box.configure(state="disabled")
        self.box.see("end")

    def nothing(self) -> None:
        self.title.configure(text="No screen found, or it is too faint from here.\n"
                             "Move the antenna closer to the screen's cable.")
        self.retry.pack(side="bottom", before=self.box, anchor="w", pady=(12, 0))
        self.root.update_idletasks()             # the text box is lower now
        self.box.see("end")
        self.art.stir()

    def close(self) -> None:
        self.art.stop()
        self.frame.destroy()


class _Art:
    """The name and the dots. They move by themselves on the page that waits for the user. During the
    search the computer has better things to do: there they only move when a line is written."""

    def __init__(self, tk, frame) -> None:
        from PIL import ImageTk

        self.new = ImageTk.PhotoImage
        self.frame = frame
        self.cell = max(2, round(frame.winfo_fpixels("1i") / 24))
        self.name = tk.Label(frame, bg=BACK, bd=0)
        self.back = tk.Label(frame, bg=BACK, bd=0)
        self.beside, self.above = [self.name], None
        self.dots, self.place = None, None
        self.moved = 0.0                         # seconds the dots have been moving
        self.last = self.sync = time.monotonic()    # sync: when the name began to fall into place
        self.in_step = False
        self.until = self.shine = 0.0
        self.job = None
        text = dither.picture(dither.name(), self.cell)
        self.text = self.new("RGB", text.size)
        self.name.configure(image=self.text)

    def show(self, beside: list, above) -> None:
        """The dots fill what is free to the right of `beside`, down to `above` or to the bottom."""
        self.beside, self.above = [self.name, *beside], above
        self.sync, self.in_step = time.monotonic(), False
        self.stir()

    def stir(self, glow: bool = False) -> None:
        now = time.monotonic()
        self.until = max(self.until, now + STIR_S)
        if glow:
            self.shine = self.until = now + GLOW_S
        if self.job is None:
            self.last = now
            self.job = self.frame.after(1, self._step)

    def stop(self) -> None:
        if self.job is not None:
            self.frame.after_cancel(self.job)
            self.job = None

    def _step(self) -> None:
        now = time.monotonic()
        self.moved += min(now - self.last, 2 * FRAME_MS / 1000)
        self.last = now
        left = 1 - (now - self.sync) / SYNC_S
        if not self.in_step:
            self.in_step = left <= 0
            self.text.paste(dither.picture(dither.name(slip=9 * max(0.0, left) ** 3), self.cell))
        self._draw(max(0.0, (self.shine - now) / GLOW_S))
        waits = self.above is None or now < self.until or not self.in_step
        self.job = self.frame.after(FRAME_MS, self._step) if waits else None

    def _draw(self, glow: float) -> None:
        c = self.cell
        left = max(w.winfo_x() + w.winfo_reqwidth() for w in self.beside) + 6 * c
        width = self.frame.winfo_width() - left
        height = self.above.winfo_y() - 2 * c if self.above else self.frame.winfo_height()
        rows, cols = -(-height // c), -(-width // c)
        if rows < 4 or cols < 8:                 # no room
            self.back.place_forget()
            self.place = None
            return
        if self.place != (left, rows, cols):
            self.place = left, rows, cols
            self.dots = dither.Dots(rows, cols)
            self.photo = self.new("RGB", (cols * c, rows * c))
            self.back.configure(image=self.photo)
            self.back.place(x=left, y=0, bordermode="ignore")
            self.back.lower()
        self.photo.paste(dither.picture(self.dots.cells(self.moved, glow), c))


class _Beside:
    """A call on another thread, so that the window stays alive."""

    def __init__(self, call: Callable) -> None:
        self.out: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, args=(call,), daemon=True)
        self.thread.start()

    def _run(self, call: Callable) -> None:
        try:
            self.out.put((call(), None))
        except Exception as e:                   # told to whoever asks for the result
            self.out.put((None, e))

    def done(self) -> bool:
        return not self.out.empty()

    def result(self):
        value, error = self.out.get()
        if error is not None:
            raise error
        return value
