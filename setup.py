"""Settings live in pyproject.toml. This adds two optional C files: if they can't be compiled the
install carries on and the same steps run in Python."""

import sys

from setuptools import Extension, setup

# no fused multiply-add: it rounds differently and could break ties another way than Python does
flags = [] if sys.platform == "win32" else ["-O2", "-ffp-contract=off"]
setup(ext_modules=[Extension("rephos.colorize._merge", ["src/rephos/colorize/_merge.c"],
                             extra_compile_args=flags, optional=True),
                   Extension("rephos.live._clear", ["src/rephos/live/_clear.c"],
                             extra_compile_args=[] if sys.platform == "win32" else ["-O3"],
                             optional=True)])
