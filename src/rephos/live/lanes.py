"""Work beside the window: a few threads that each do one thing, and a bell that tells when one is done.

The window can only be touched by the thread that made it, and has to answer at once. So that thread
hands out the heavy work and looks after the window while it waits. The maths lets go of Python's lock,
so the lanes really run at the same time on a computer with several cores."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterator

WAIT_S = 0.015                  # at most, between two looks at what the user does


class Bell:
    """Rung by whoever finishes something, heard by the one thread that waits for all of them."""

    def __init__(self) -> None:
        self._rung = threading.Event()

    def ring(self) -> None:
        self._rung.set()

    def wait(self, seconds: float = WAIT_S) -> None:
        """Until it rings, or for so long. What was finished before counts too."""
        self._rung.wait(seconds)
        self._rung.clear()


class Lane:
    """One job at a time on a thread of its own. inline: at once, in run() itself, for a recording that
    is read as fast as it goes: the same every time, however fast the computer."""

    def __init__(self, bell: Bell, inline: bool = False) -> None:
        self.bell, self.inline = bell, inline
        self.idle = True
        self._done: tuple[object, BaseException | None] | None = None
        self._jobs: queue.SimpleQueue[Callable[[], object] | None] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None

    def run(self, job: Callable[[], object]) -> None:
        """Only while it is idle."""
        assert self.idle, "a lane does one job at a time"
        if self.inline:
            self._done = job(), None
            return
        self.idle = False
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, daemon=True)
            self._thread.start()
        self._jobs.put(job)

    def _work(self) -> None:
        while (job := self._jobs.get()) is not None:
            try:
                self._done = job(), None
            except BaseException as e:      # raised again where the result is used
                self._done = None, e
            del job                         # what it holds may be large
            self.idle = True
            self.bell.ring()

    def take(self) -> object | None:
        """What the last job gave, once."""
        if not self.idle or self._done is None:
            return None
        (out, error), self._done = self._done, None
        if error is not None:
            raise error
        return out

    def close(self) -> None:
        self._jobs.put(None)
        if self._thread is not None:
            self._thread.join(2)


def ahead(items: Iterator, ready: Callable[[], bool], meanwhile: Callable[[], bool] | None = None,
          depth: int = 3, bell: Bell | None = None,
          wait_s: Callable[[], float] = lambda: WAIT_S) -> Iterator:
    """The same items, made on a second thread: one at a time, and from when ready() says so up to
    `depth` ahead, so that two cores share the work. What is left of those when the caller stops is
    lost. meanwhile: called all the time while there is nothing to do yet, so that a window answers at
    once; ends it all by returning False. wait_s: until it is to be called again at the latest."""
    bell = bell or Bell()
    made: queue.SimpleQueue = queue.SimpleQueue()
    wanted, done, end = threading.Semaphore(1), threading.Event(), object()

    def work() -> None:
        try:
            for _ in iter(wanted.acquire, None):
                if done.is_set():
                    return
                item = next(items, end)
                made.put((item, None))
                bell.ring()
                if item is end:
                    return
        except BaseException as e:      # raised again where the items are used
            made.put((end, e))
            bell.ring()

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    alone = False
    try:
        while True:
            try:
                item, error = made.get(block=meanwhile is None)
            except queue.Empty:
                if not meanwhile():
                    return
                bell.wait(wait_s())
                continue
            if error is not None:
                raise error
            if item is end:
                return
            yield item
            wanted.release()
            if not alone and ready():
                alone = True
                wanted.release(depth)
    finally:
        done.set()
        wanted.release()
        worker.join(2)
