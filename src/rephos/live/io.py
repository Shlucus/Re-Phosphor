"""Sample sources and frame sinks for `rephos live`.

Sources yield raw rtl_sdr-format bytes (interleaved uint8 I/Q):
  * RtlSdrSource - runs `rtl_sdr ... -` and reads its stdout (local radio, no extra deps)
  * FileSource   - replays a .cu8 file, optionally paced to real time
Sinks take uint8 grey frames:
  * TkSink       - a Tk window on the local display (default)
  * FfplaySink   - pipes raw frames into ffplay
  * PngSink      - rewrites one PNG every refresh (view it from anywhere)
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np

from rephos.live.look import Look


class RtlSdrSource:
    def __init__(self, freq_hz: float, rate_sps: float, gain_db: float, device: int = 0,
                 ppm: int = 0) -> None:
        exe = shutil.which("rtl_sdr")
        if exe is None:
            raise FileNotFoundError("rtl_sdr not found (apt install rtl-sdr)")
        self.cmd = [exe, "-d", str(device), "-f", str(int(freq_hz)), "-s", str(int(rate_sps)),
                    "-g", str(gain_db), "-p", str(ppm), "-"]
        self.proc: subprocess.Popen | None = None
        self.rate_sps = float(rate_sps)
        self.backlog = 2  # chunks; more only adds delay
        self.realtime = True
        self.last_gap_bytes = 0
        self.dropped_s = 0.0
        self.stopped = False  # no more samples will come

    def chunks(self, nbytes: int) -> Iterator[bytes]:
        """Chunks of exactly `nbytes`. A reader thread keeps rtl_sdr's pipe drained; if we fall
        behind by more than `backlog` chunks, whole chunks are dropped here and the bytes lost
        before each delivered chunk are in `last_gap_bytes` (so the lock can step over them)."""
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=0)
        assert self.proc.stdout is not None
        out = self.proc.stdout
        q: queue.Queue = queue.Queue(maxsize=self.backlog)

        def reader() -> None:
            gap = 0
            while True:
                buf = bytearray()
                while len(buf) < nbytes:
                    b = out.read(nbytes - len(buf))
                    if not b:
                        q.put(None)
                        return
                    buf += b
                try:
                    q.put_nowait((gap, bytes(buf)))
                    gap = 0
                except queue.Full:
                    gap += nbytes

        threading.Thread(target=reader, daemon=True).start()
        while True:
            item = q.get()
            if item is None:
                self.stopped = True
                return
            self.last_gap_bytes, data = item
            self.dropped_s += self.last_gap_bytes / 2 / self.rate_sps
            yield data

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class FileSource:
    def __init__(self, path: str | Path, rate_sps: float, realtime: bool = True,
                 loop: bool = False) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.rate = rate_sps
        self.realtime = realtime
        self.loop = loop

    def chunks(self, nbytes: int) -> Iterator[bytes]:
        t0, sent = time.monotonic(), 0
        while True:
            with self.path.open("rb") as f:
                while b := f.read(nbytes):
                    if len(b) < nbytes:
                        break
                    if self.realtime:
                        ahead = sent / (2 * self.rate) - (time.monotonic() - t0)
                        if ahead > 0:
                            time.sleep(ahead)
                    sent += len(b)
                    yield b
            if not self.loop:
                return

    def close(self) -> None:
        pass


class Fitted(NamedTuple):
    """A picture as large as the window wants it, grey and in the colours of the look."""

    picture: object             # both PIL images
    look: Look
    painted: object


class TkSink:
    """Window via Tk (ships with Python). Call poll() often so the window stays responsive."""

    def __init__(self, scale_w: int, scale_h: int, title: str = "rephos live",
                 sidebar: bool = False) -> None:
        try:
            import tkinter as tk
        except ImportError as e:
            raise FileNotFoundError("Python's tkinter is missing (apt install python3-tk)") from e

        self._tk = tk
        try:
            self.root = tk.Tk()
        except tk.TclError as e:
            raise ConnectionError(f"can't open a window here: {e}. --no-window with --png works "
                                  "without one") from e
        self.root.title(title)
        self.root.configure(background="black")
        self.size = (scale_w, scale_h)
        self.look = Look()
        self.sidebar = self.stats = None
        if sidebar:
            from rephos.live.sidebar import Sidebar
            from rephos.live.stats import StatsBar

            self.stats = StatsBar(tk, self.root)
            self.sidebar = Sidebar(tk, self.root, self.save, self.paint, stats=self.stats.switch,
                                   clean=self.stats.clear)
        self.label = tk.Label(self.root, background="black", borderwidth=0)
        self.label.pack(side="left", expand=True)
        self.alive = True
        self._stopped = False
        self._report = self.root.report_callback_exception
        self.root.report_callback_exception = self._failed
        self.root.protocol("WM_DELETE_WINDOW", self._closed)
        # Escape is for the small windows over the picture: one press too many must not end it all
        for key in ("<Control-q>", "<Control-Q>"):
            self.root.bind_all(key, lambda _e: self._closed())
        # over the picture: says why it stands still
        self._note = tk.Label(self.root, background="#101214", foreground="#e8eaeb", padx=12, pady=6)
        self._photo = self._picture = self._frame = None
        self._photos: dict = {}              # one for grey pictures, one for colours
        # (phase) -> the last picture that way; set by who shows pictures that have a phase
        self.redraw: Callable[[bool], np.ndarray] | None = None
        self.start = None                    # the pages before the first picture
        self._told: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._pages: list = []
        if sidebar:
            # a black picture, so the window doesn't jump when the first real one comes
            self.show(np.zeros((1, 1), np.uint8))
            self._picture = None
        self.poll()

    def _closed(self) -> None:
        self.alive = False

    def _failed(self, kind, value, where) -> None:
        """Tk only prints what goes wrong in something it calls. Ctrl+C must still end the program."""
        if issubclass(kind, KeyboardInterrupt):
            self._stopped = True
        else:
            self._report(kind, value, where)

    def poll(self) -> bool:
        if self.alive:
            try:
                lines = []
                while not self._told.empty():
                    lines.append(self._told.get())
                if lines and self.start is not None:
                    self.start.add(lines)
                if self.stats is not None and self.start is None:
                    self.stats.tick()
                self.root.update()
            except self._tk.TclError as e:
                self.alive = False
                sys.stderr.write(f"\nthe window closed by itself: {e}\n")
        if self._stopped:
            self._stopped = False
            raise KeyboardInterrupt
        return self.alive

    def fit(self, frame: np.ndarray) -> Fitted:
        """The slow half of show(): touches nothing of the window, so any thread may do it."""
        look, picture = self.look, self._fit(frame)
        return Fitted(picture, look, look.paint(picture))

    def show(self, frame: np.ndarray, fitted: Fitted | None = None) -> bool:
        """fitted: what fit() made of it, if somebody did that already."""
        if not self.alive:
            return False
        if frame is not self._frame:             # the same one again is on the window already
            fitted = fitted or self.fit(frame)
            self._picture = fitted.picture
            # the user may have changed the colours since
            self._put(fitted.painted if fitted.look == self.look else None)
            self._frame = frame
        self._note.place_forget()
        if self.start is not None:
            self.start.close()
            self.start = None
        return self.poll()

    def _fit(self, frame: np.ndarray):
        from PIL import Image

        w, h = self.size
        rows, bins = frame.shape
        if bins > w:
            im = Image.fromarray(np.ascontiguousarray(frame, np.uint8), mode="L")
            return im.resize((w, h), Image.BOX)
        # BOX: shrinking 1080 lines keeps them all. Bins only get wider here, which is each one again
        # and again: the same picture for a fraction of the work, so that comes last
        if rows != h:
            im = Image.fromarray(np.ascontiguousarray(frame, np.uint8), mode="L")
            frame = np.asarray(im.resize((bins, h), Image.BOX))
        at = ((np.arange(w) + 0.5) * (bins / w)).astype(np.intp)
        return Image.fromarray(np.take(frame.astype(np.uint8, copy=False), at, axis=1), mode="L")

    def _put(self, painted=None) -> None:
        """The picture on the window, in the colours asked for. painted: it has them already."""
        from PIL import ImageTk

        im = painted or self.look.paint(self._picture)
        photo = self._photos.get(im.mode)
        if photo is None or (photo.width(), photo.height()) != im.size:
            # Tk has less work with a grey one. A new one makes it lay the window out again
            photo = self._photos[im.mode] = ImageTk.PhotoImage(im.mode, im.size)
        photo.paste(im)
        if photo is not self._photo:
            self._photo = photo
            self.label.configure(image=photo)

    def paint(self, look: Look) -> None:
        """Another look, at once: also on a picture that stands still."""
        other, self.look = look.phase != self.look.phase, look
        if self._picture is not None and self.alive:
            if other and self.redraw is not None:
                self._picture = self._fit(self.redraw(look.phase))
            self._put()

    def welcome(self):
        """Opens the pages that are there before the first picture."""
        from rephos.live.start import Start

        self.start = Start(self._tk, self.root, self.poll,
                           lambda: self.sidebar and self.sidebar.ask("search"))
        # held to the end: Python may clear away what nobody holds on another thread, and Tk can't
        self._pages.append(self.start)
        return self.start

    def live(self, late_s: float) -> None:
        """Something new is on show, this long after the radio heard it."""
        if self.stats is not None:
            now = self.sidebar.now
            self.stats.live(late_s, recording=now is not None and now.gain_db is None)

    def tell(self, text: str) -> None:
        """A line of what the search is doing. From any thread."""
        self._told.put(text.strip())

    def nothing(self) -> None:
        """No screen found, and the user can search again."""
        if self.start is not None and self.alive:
            self.start.nothing()

    def note(self, text: str) -> None:
        """Shown over the picture until the next one comes."""
        if self.alive:
            self._note.configure(text=text)
            self._note.place(in_=self.label, relx=0.5, rely=0.03, anchor="n")

    def save(self) -> str:
        """The picture on show as a .png in the current folder; returns what to tell the user."""
        if self._picture is None:
            return "no picture yet"
        path = Path(time.strftime("rephos_%Y%m%d_%H%M%S.png"))
        try:
            self.look.paint(self._picture).save(path)
        except OSError as e:
            return f"not saved: {e.strerror}"
        return f"saved {path}"

    def close(self) -> None:
        if self.stats is not None:
            self.stats.close()
        try:
            self.root.destroy()
        except self._tk.TclError:
            pass


class FfplaySink:
    """Window via ffplay. It starts on the first frame, so the frame size (which depends on how
    finely the fold can bin, known only once the line rate is measured) needn't be known."""

    def __init__(self, scale_w: int, scale_h: int, title: str = "rephos live") -> None:
        self.exe = shutil.which("ffplay")
        if self.exe is None:
            raise FileNotFoundError("ffplay not found (apt install ffmpeg)")
        self.scale = (scale_w, scale_h)
        self.title = title
        self.size: tuple[int, int] | None = None
        self.proc: subprocess.Popen | None = None

    def _start(self, width: int, height: int) -> None:
        self.size = (width, height)
        sw, sh = self.scale
        self.proc = subprocess.Popen(
            [self.exe, "-loglevel", "error", "-window_title", self.title,
             "-probesize", "32", "-analyzeduration", "0", "-f", "rawvideo",
             "-pixel_format", "gray", "-video_size", f"{width}x{height}", "-framerate", "25",
             "-fflags", "nobuffer", "-flags", "low_delay", "-framedrop",
             "-vf", f"scale={sw}:{sh}:flags=neighbor,setsar=1", "-i", "-"],
            stdin=subprocess.PIPE)

    def show(self, frame: np.ndarray) -> bool:
        if self.proc is None:
            self._start(frame.shape[1], frame.shape[0])
        assert self.proc is not None
        if frame.shape[::-1] != self.size or self.proc.poll() is not None:
            return self.proc.poll() is None
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(np.ascontiguousarray(frame, np.uint8).tobytes())
            self.proc.stdin.flush()
        except BrokenPipeError:
            return False
        return True

    def close(self) -> None:
        if self.proc is None:
            return
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
        if self.proc.poll() is None:
            self.proc.terminate()


class PngSink:
    def __init__(self, path: str | Path, scale_w: int | None = None,
                 scale_h: int | None = None) -> None:
        self.path = Path(path)
        self.scale_w = scale_w
        self.scale_h = scale_h

    def show(self, frame: np.ndarray) -> bool:
        from PIL import Image

        im = Image.fromarray(frame, mode="L")
        if self.scale_w:
            im = im.resize((self.scale_w, self.scale_h or frame.shape[0]), Image.BOX)
        tmp = self.path.with_suffix(".tmp.png")
        im.save(tmp, compress_level=1)   # speed over size: this file is rewritten every view
        try:
            tmp.replace(self.path)
        except PermissionError:          # Windows: a viewer has it open; skip this view
            pass
        return True

    def close(self) -> None:
        pass


class Mp4Sink:
    """Writes every view to an H.264 .mp4 through ffmpeg, one view per 1/fps seconds of
    video (fps = 1 / the view refresh, so replays play back at the recording's speed)."""

    def __init__(self, path: str | Path, fps: float, scale_w: int | None = None,
                 scale_h: int | None = None) -> None:
        self.exe = shutil.which("ffmpeg")
        if self.exe is None:
            raise FileNotFoundError("ffmpeg not found (apt install ffmpeg)")
        self.path = Path(path)
        self.fps = fps
        self.scale = (scale_w, scale_h)
        self.size: tuple[int, int] | None = None
        self.proc: subprocess.Popen | None = None

    def show(self, frame: np.ndarray) -> bool:
        h, w = frame.shape
        if self.proc is None:
            self.size = (w, h)
            sw, sh = self.scale
            # even sizes for yuv420p; nearest keeps the fold's bins honest
            vf = (f"scale={(sw or w) // 2 * 2}:{(sh or h) // 2 * 2}:flags=neighbor,"
                  "setsar=1,format=yuv420p")
            self.proc = subprocess.Popen(
                [self.exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "gray",
                 "-video_size", f"{w}x{h}", "-framerate", f"{self.fps:g}", "-i", "-",
                 "-vf", vf, "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                 "-r", "30", str(self.path)], stdin=subprocess.PIPE)
        if (w, h) != self.size:
            return True                  # a size change mid-stream (rare): skip the view
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(np.ascontiguousarray(frame, np.uint8).tobytes())
        except BrokenPipeError:
            return False
        return True

    def close(self) -> None:
        if self.proc is not None and self.proc.stdin:
            self.proc.stdin.close()
            self.proc.wait()
