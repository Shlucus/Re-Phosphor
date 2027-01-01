"""Settings live in pyproject.toml. This adds three optional C files: if they can't be compiled the
install carries on and the same steps run in Python. Only a HackRF can't be used then."""

import sys

from setuptools import Extension, setup

# no fused multiply-add: it rounds differently, breaks ties another way than Python does, and tips other
# choices about what has moved in the live view, only on machines that have it
exact = [] if sys.platform == "win32" else ["-ffp-contract=off"]
fast = [] if sys.platform == "win32" else ["-O3"]
setup(ext_modules=[Extension("rephos.colorize._merge", ["src/rephos/colorize/_merge.c"],
                             extra_compile_args=["-O2", *exact] if exact else [], optional=True),
                   Extension("rephos.live._clear", ["src/rephos/live/_clear.c"],
                             extra_compile_args=fast + exact, optional=True),
                   Extension("rephos.live._ring", ["src/rephos/live/_ring.c"],
                             extra_compile_args=fast, optional=True)])
