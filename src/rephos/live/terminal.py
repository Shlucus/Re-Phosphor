"""Messages for the terminal that never hold up the picture.

A terminal that stops reading makes every write wait: one that is paused or belongs to a locked screen,
or a Windows console with text selected in it. The live view writes a line a few times a second, so the
window would stand still with it. Here a thread of its own does the writing, and what a stopped terminal
can't take is left out."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator

MOST = 200                      # texts kept for a terminal that doesn't read
LAST_S = 1.0                    # at most, for the last words at the end


class Unhurried:
    """In the place of sys.stdout or sys.stderr: write() returns at once, whatever the terminal does."""

    def __init__(self, stream) -> None:
        self.stream = stream
        # straight to the file: Python's own buffer would be waited for again when the program ends
        self._fd = os.dup(stream.fileno())
        console = os.name == "nt" and stream.isatty()       # takes bytes in a code page of its own
        self.encoding = "ascii" if console else stream.encoding or "utf-8"
        self._texts: deque[str] = deque(maxlen=MOST)
        self._news = threading.Condition()
        self._busy = self._over = False
        threading.Thread(target=self._work, daemon=True).start()

    def write(self, text: str) -> int:
        with self._news:
            if text.startswith("\r") and self._texts and self._texts[-1].startswith("\r"):
                self._texts.pop()           # a newer state of the same line
            self._texts.append(text)
            self._news.notify_all()
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return self.stream.isatty()

    def fileno(self) -> int:
        return self.stream.fileno()

    def _work(self) -> None:
        while True:
            with self._news:
                self._busy = False
                self._news.notify_all()
                self._news.wait_for(lambda: self._texts or self._over)
                if not self._texts:
                    break
                text, self._busy = self._texts.popleft(), True
            data = text.replace("\n", os.linesep).encode(self.encoding, "replace")
            with contextlib.suppress(OSError):              # the terminal was closed
                while data:
                    data = data[os.write(self._fd, data):]
        os.close(self._fd)

    def close(self, until: float) -> None:
        """Waits for the last words, but not for a terminal that doesn't take them."""
        with self._news:
            self._news.wait_for(lambda: not self._texts and not self._busy,
                                max(0.0, until - time.monotonic()))
            self._over = True
            self._news.notify_all()


@contextlib.contextmanager
def unhurried() -> Iterator[None]:
    """print() and sys.stderr.write() inside don't wait for the terminal."""
    before, mine = (sys.stdout, sys.stderr), []
    new = []
    for stream in before:
        try:
            stream.flush()
            new.append(Unhurried(stream))
            mine.append(new[-1])
        except (AttributeError, OSError, ValueError):       # none at all, or only in memory
            new.append(stream)
    sys.stdout, sys.stderr = new
    try:
        yield
    finally:
        sys.stdout, sys.stderr = before
        until = time.monotonic() + LAST_S
        for stream in mine:
            stream.close(until)
