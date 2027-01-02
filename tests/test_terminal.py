"""Messages for the terminal never hold up the live view."""

import os
import subprocess
import sys
import time

import pytest

from rephos.live.terminal import MOST, unhurried

LOUD = """
import sys, time
from rephos.live.terminal import unhurried
began = time.monotonic()
with unhurried():
    for i in range(5000):
        print(f"{i:5d} " + 100 * "x")
        sys.stderr.write(f"\\r{i:5d} " + 100 * "y")
        sys.stderr.flush()
    took = time.monotonic() - began
open(sys.argv[1], "w").write(str(took))
"""


def test_a_terminal_that_stops_reading_holds_nothing_up(tmp_path):
    # a pipe nobody reads is full after 64 kB, like a stopped terminal
    p = subprocess.Popen([sys.executable, "-c", LOUD, tmp_path / "took"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert p.wait(30) == 0                  # ends by itself too
        assert float((tmp_path / "took").read_text()) < 5
    finally:
        p.kill()
        p.stdout.close()
        p.stderr.close()


def test_everything_arrives_where_it_is_read(capfd):
    with unhurried():
        for i in range(MOST // 4):
            print(f"line {i}")
        print("the end", file=sys.stderr)
    out, err = capfd.readouterr()
    assert out.split("\n") == [*(f"line {i}" for i in range(MOST // 4)), ""]
    assert err == "the end\n"


@pytest.mark.skipif(os.name == "nt", reason="no pseudo terminals")
def test_only_the_newest_state_is_kept_for_a_stopped_terminal():
    there, here = os.openpty()
    stream = os.fdopen(here, "w")
    before = sys.stdout, sys.stderr
    sys.stderr = stream
    try:
        with unhurried():
            assert sys.stderr.isatty()
            for i in range(2000):
                sys.stderr.write(f"\r{i:5d} " + 100 * "x")
                if i < 200:
                    time.sleep(0.001)           # time for the writer to fill the terminal and stop
            assert len(sys.stderr._texts) == 1
            assert sys.stderr._texts[0].startswith("\r 1999")
            os.set_blocking(there, False)
            seen = b""
            until = time.monotonic() + 5
            while b" 1999" not in seen and time.monotonic() < until:
                try:
                    seen += os.read(there, 65536)
                except BlockingIOError:
                    time.sleep(0.01)
            assert b" 1999" in seen             # reading again shows how things are now
    finally:
        sys.stdout, sys.stderr = before
        os.close(there)
        stream.close()
