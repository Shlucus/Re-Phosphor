"""The thin bar on top of the live window."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from test_clear import FREQ, FS, Source, leak
from test_sidebar import Strip, Window, window  # noqa: F401

from rephos.live import stats
from rephos.live.options import Options
from rephos.live.run import LiveConfig, run_clear
from rephos.live.sidebar import OFF_S, Status
from rephos.live.still import inside


def test_what_linux_counts_is_read(tmp_path) -> None:
    if sys.platform == "win32":
        pytest.skip("Windows is asked directly")
    (tmp_path / "stat").write_text("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 1 1 1\n")
    old = stats.cpu_counts(tmp_path)
    (tmp_path / "stat").write_text("cpu  160 0 90 880 70 0 0 0 0 0\n")
    assert old == (150, 1000) and stats.share(stats.cpu_counts(tmp_path), old) == 0.5
    (tmp_path / "meminfo").write_text("MemTotal: 8000 kB\nMemFree: 1 kB\nMemAvailable: 6000 kB\n")
    assert stats.memory(tmp_path) == (2000 * 1024, 8000 * 1024)
    assert stats.cpu_counts(tmp_path / "no") is None and stats.memory(tmp_path / "no") is None


def test_this_computer_can_be_read() -> None:
    if not (sys.platform == "win32" or sys.platform.startswith("linux")):
        pytest.skip("not told there")
    busy, every = stats.cpu_counts()
    used, total = stats.memory()
    assert 0 <= busy <= every and 0 < used < total


def test_graphics_of_a_raspberry_pi_and_amd(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(stats, "_nvidia", lambda: None)
    assert stats.gpu_reader(tmp_path) is None
    amd = tmp_path / "card1" / "device" / "gpu_busy_percent"
    amd.parent.mkdir(parents=True)
    amd.write_text("37\n")
    assert stats.gpu_reader(tmp_path)() == 0.37
    pi = tmp_path / "card0" / "device" / "gpu_stats"
    pi.parent.mkdir(parents=True)
    table = "queue\ttimestamp\tjobs\truntime\nbin\t{0}\t5\t{1}\nrender\t{0}\t5\t{2}\n"
    pi.write_text(table.format(1000, 10, 100))
    read = stats.gpu_reader(tmp_path)
    pi.write_text(table.format(2000, 110, 350))
    assert read() == 0.25                        # the busier of the two


def test_the_estimate_follows_the_real_likeness() -> None:
    """Against the same picture without noise: averaged it may be too low, never much too high."""
    def last(snr_db: float, max_s: float) -> tuple[np.ndarray, float]:
        strip = Strip([], pictures=10**6)
        strip.options, strip.look = Options(remember=False), None
        kept = []

        class Keep(Window):
            def show(self, g: np.ndarray) -> bool:
                kept[:] = [g.copy()]
                return True

        run_clear(LiveConfig(rate_sps=FS), Source(leak(8.0, snr_db, seed=3)), [Keep(strip)], FREQ,
                  max_s=max_s, log=lambda m: None)
        return inside(kept[0].astype(float)).ravel(), strip.seen[-1].clean

    clear, sure = last(20, 30.0)
    assert sure > 0.95
    for snr_db, max_s, over, under in ((-14, 30.0, 0.03, 0.15), (6, OFF_S, 0.1, 0.1)):
        g, guess = last(snr_db, max_s)
        real = np.corrcoef(g, clear)[0, 1]
        assert real - under < guess < real + over
    assert stats.estimate(0.0, 5.0) == 0.0 and stats.estimate(-1.0, 5.0) == 0.0
    assert stats.alike(np.zeros((2, 2)), np.ones((2, 2))) == 0.0


def text(bar, name: str) -> str:
    return bar.values[name].cget("text")


def test_the_bar_shows_and_hides_and_remembers(window, monkeypatch) -> None:  # noqa: F811
    bar, side = window.stats, window.sidebar
    monkeypatch.setattr(stats, "gpu_reader", lambda: None)
    bar.looked = False
    bar.due = 0.0
    window.poll()
    assert bar.frame.winfo_ismapped() and bar.frame.winfo_y() == 0
    assert bar.frame.winfo_width() == window.root.winfo_width()
    assert bar.frame.winfo_height() <= side.row + 2                # thin
    assert " GB" in text(bar, "Memory") and text(bar, "GPU") == "not available"
    assert text(bar, "Detail") == "-"
    side.toggle()                                                  # the strip away, the bar stays
    side.status(Status(True, 0.9, 3.0, 0.0, FS, 0.0, np.zeros(0, np.complex64), True, 0.999))
    bar.due = 0.0
    window.poll()
    assert text(bar, "Detail").startswith("~0.99") and text(bar, "CPU") != ""
    side.toggle()
    side.switch_stats()
    window.poll()
    assert not bar.frame.winfo_ismapped() and not Options().stats
    monkeypatch.setattr(stats, "memory", lambda: pytest.fail("looked while hidden"))
    bar.due = 0.0
    window.poll()
    monkeypatch.undo()
    side.switch_stats()
    window.poll()
    assert bar.frame.winfo_ismapped() and bar.frame.winfo_y() == 0
