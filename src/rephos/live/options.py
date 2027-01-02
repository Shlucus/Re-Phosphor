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
              "Measured at 1.5 ft: headline match 0.67 -> 0.83 at 800x600, 0.59 -> 0.77 at "
              "1280x720.",
              "Keeps the live picture's long average and adds only the extra detail; each pass "
              "makes that detail clearer.",
              "By default it waits for you to press Join now. Timing and passes: Advanced "
              "settings."),
        cons=("The picture pauses for about 8 s per pass while the radio listens on each side.",
              "Several seconds of computer time per pass on a small computer (uConsole: about "
              "10 s of one core).",
              "Only for still screens, and only with radios that can change frequency without "
              "stopping (RTL-SDR through rtl_tcp, SoapySDR).",
              "Not yet as clear on a weak signal: the joined detail can look grainy."),
        warn="Slice joining listens beside the band for about 8 s per pass while the screen is "
             "still, and the picture pauses meanwhile. It then shows finer detail. By default it "
             "waits for you to press Join now; set Mode to Automatic in Advanced settings to "
             "have it start by itself."),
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
SHOWN = {"stats": True}         # parts of the window that can be hidden, as they start the first time


@dataclass(frozen=True)
class Setting:
    """A finer setting of one option, shown under Advanced settings. choices: the words to pick
    from; otherwise a number from low to high in steps of step."""
    key: str
    of: str                         # the option it belongs to
    name: str
    start: float | str
    tell: str                       # one line on what it changes
    choices: tuple[str, ...] = ()
    low: float = 0.0
    high: float = 0.0
    step: float = 1.0
    unit: str = ""
    scale: float = 1.0              # shown as the value times this (0.4 shown as 40 %)
    only: str = ""                  # "key=value": does something only then, else shown off

    def fit(self, v):
        """v made one of the values this setting can have, or the start value."""
        if self.choices:
            return v if v in self.choices else self.start
        try:
            v = float(v)
        except (TypeError, ValueError):
            return self.start
        v = min(self.high, max(self.low, v))
        return round(round((v - self.low) / self.step) * self.step + self.low, 6)


SETTINGS = (
    Setting("join_mode", "join", "Mode", "Manual",
            "Manual: joining starts when you press Join now. Automatic: it starts by itself "
            "whenever the screen stays still, except with a fast radio (HackRF), which hears most of "
            "that detail anyway.", choices=("Manual", "Automatic")),
    Setting("join_listen_s", "join", "Listening time", 3.0,
            "How long the radio listens on each side of the band in every pass. Longer gives "
            "cleaner detail, but the picture pauses longer.", low=1.0, high=10.0, step=0.5,
            unit="s"),
    Setting("join_rounds", "join", "Passes", 4,
            "How many passes to join each time. More passes give cleaner detail but take "
            "longer and use more of the computer.", low=1, high=10, step=1),
    Setting("join_between_s", "join", "Time between passes", 15.0,
            "Automatic mode only: how long to wait between two passes.", low=0.0, high=120.0,
            step=5.0, unit="s", only="join_mode=Automatic"),
    Setting("join_average", "join", "Average passes", "On",
            "On: the passes are averaged together before joining, so noisy passes add up to a "
            "clean picture. Off: each pass is joined on its own and very noisy ones are skipped.",
            choices=("On", "Off")),
    Setting("join_still_s", "join", "Wait for still screen", 8.0,
            "How long the screen must stay still before joining starts.", low=2.0, high=30.0,
            step=1.0, unit="s"),
    Setting("join_side", "join", "Slices on each side", 1,
            "How many slices below and above the band. More give finer detail, as long as the "
            "screen can be heard there, but each pass takes longer and uses more memory.",
            low=1, high=4, step=1),
    Setting("join_step", "join", "Slice spacing", 0.6,
            "How far each extra slice sits from the band, as a share of what the radio hears "
            "at once. Wider gives finer detail; too wide and the slices can't be lined up.",
            low=0.25, high=0.7, step=0.05, unit="%", scale=100),
)
SETTING = {s.key: s for s in SETTINGS}


def path() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "rephos" / "options"


class Options:
    """What is turned on. Read by the live view from another thread: single values, so no lock."""

    def __init__(self, where: Path | None = None, remember: bool = True) -> None:
        self.where, self.remember = where or path(), remember
        self.values = {o.key: o.on for o in OPTIONS} | SHOWN | \
            {s.key: s.start for s in SETTINGS}
        self.asked: set[str] = set()           # buttons pressed, until the live view takes them
        if remember:
            try:
                saved = json.loads(self.where.read_text())
                self.values.update({k: bool(v) for k, v in saved.items()
                                    if k in BY_KEY or k in SHOWN})
                self.values.update({k: SETTING[k].fit(v) for k, v in saved.items() if k in SETTING})
            except (OSError, ValueError, AttributeError):
                pass

    def __getattr__(self, key: str) -> bool:
        try:
            return self.__dict__["values"][key]
        except KeyError:
            raise AttributeError(key) from None

    def ask(self, key: str) -> None:
        """A button was pressed (e.g. "join": Join now)."""
        self.asked.add(key)

    def take(self, key: str) -> bool:
        """Whether the button was pressed since; it then counts as answered."""
        if key in self.asked:
            self.asked.discard(key)
            return True
        return False

    def set(self, key: str, on) -> None:
        self.values[key] = SETTING[key].fit(on) if key in SETTING else bool(on)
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
