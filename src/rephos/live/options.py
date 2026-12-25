"""Processing that costs time or computer power, each with its own switch.

Every option says what it gives and what it costs, so the user can choose: the sidebar shows this
when its name is clicked, and asks before turning on one that makes the picture slower to come or
the computer busier. The choice is remembered in ~/.config/rephos/options."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Option:
    key: str
    name: str
    on: bool                        # as it starts the first time
    pros: tuple[str, ...]
    cons: tuple[str, ...]
    warn: str = ""                  # asked before it is turned on


OPTIONS = (
    Option(
        "join", "Slice joining", True,
        pros=("Finer detail across each line: letters and thin lines get narrower and sharper.",
              "Measured at 1.5 ft: headline match 0.64 -> 0.78, bars 16 px -> 6 px.",
              "Keeps the live picture's long average and adds only the extra detail, so it gets "
              "no noisier; each round makes that detail clearer."),
        cons=("The picture stops for about 8 s per round while the radio listens 1 MHz to each "
              "side: up to 4 rounds, 15 s apart, on each still page.",
              "Several seconds of computer time per round on a small computer (uConsole: about "
              "10 s of one core).",
              "Only for still pages, and only with radios that can change frequency without "
              "stopping (RTL-SDR through rtl_tcp, SoapySDR)."),
        warn="Slice joining listens beside the band for about 8 s at a time, up to 4 times while "
             "the page stands still; the picture stops meanwhile. It then shows finer detail."),
    Option(
        "follow", "Motion following", True,
        pros=("Scrolling text and moved windows show up at once instead of smearing.",
              "Changed parts start afresh while the rest keeps its long, clean average."),
        cons=("Costs computer time on every update, even when nothing moves.",
              "On a very faint picture, noise can now and then be taken for a change."),
        warn="Motion following keeps moving and changing parts of the screen sharp. It costs "
             "computer time on every update."),
    Option(
        "foldnet", "FoldNet", False,
        pros=("A trained network takes noise out of the averaged picture: helps most when the "
              "picture is weak and grainy.",
              "Strength, Phase, invert and heat all work on the cleaned picture.",
              "Needs no PyTorch: runs on small computers too."),
        cons=("Little gain on a picture that is already strong and clean.",
              "On a very weak picture it can get letters or digits wrong: trust it less there.",
              "Keeps one core busy for a moment every few seconds (about 0.3 s on a PC, more on "
              "a small computer); moving parts can lag behind a little.",
              "Needs a model file, which does not come with rephos."),
        warn="FoldNet cleans the averaged picture with a neural network every few seconds. It "
             "helps most on weak pictures, keeps the computer busier, and on very weak ones it "
             "can get letters wrong."),
)
BY_KEY = {o.key: o for o in OPTIONS}


def path() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "rephos" / "options"


class Options:
    """What is turned on. Read by the live view from another thread: single values, so no lock."""

    def __init__(self, where: Path | None = None, remember: bool = True) -> None:
        self.where, self.remember = where or path(), remember
        self.values = {o.key: o.on for o in OPTIONS}
        if remember:
            try:
                saved = json.loads(self.where.read_text())
                self.values.update({k: bool(v) for k, v in saved.items() if k in self.values})
            except (OSError, ValueError, AttributeError):
                pass

    def __getattr__(self, key: str) -> bool:
        try:
            return self.__dict__["values"][key]
        except KeyError:
            raise AttributeError(key) from None

    def set(self, key: str, on: bool) -> None:
        self.values[key] = bool(on)
        if self.remember:
            try:
                self.where.parent.mkdir(parents=True, exist_ok=True)
                self.where.write_text(json.dumps(self.values))
            except OSError:
                pass


def foldnet_model() -> Path | None:
    """The FoldNet model file: REPHOS_FOLDNET, or foldnet.npz in ~/.local/share/rephos."""
    told = os.environ.get("REPHOS_FOLDNET")
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    for p in ([Path(told)] if told else []) + [data / "rephos" / "foldnet.npz"]:
        if p.is_file():
            return p
    return None


def foldnet_missing() -> str:
    """Why FoldNet can't run here, or an empty string."""
    if foldnet_model() is None:
        return ("FoldNet needs a model file: put foldnet.npz in ~/.local/share/rephos, or name it "
                "in REPHOS_FOLDNET.")
    return ""
