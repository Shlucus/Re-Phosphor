"""Pydantic config schema + YAML loader (roadmap Section 9).

One YAML per run. Every section rejects unknown keys so a typo fails loudly instead of being
silently ignored (principle #3: config over code, no magic numbers).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

STAGES: tuple[str, ...] = (
    "capture",
    "raster",
    "stack",
    "restore",
    "transcribe",  # RESERVED post-G1 hook (roadmap 3.4); never runs in the PoC
    "classify",
    "colorize",
    "upscale",
    "report",
)
StageName = Literal[
    "capture", "raster", "stack", "restore", "transcribe", "classify", "colorize", "upscale",
    "report",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunConfig(_Strict):
    name: str = "run"
    seed: int = 1337
    stages: list[StageName] = Field(default_factory=lambda: ["capture", "raster", "stack"])
    runs_dir: Path = Path("runs")

    @field_validator("stages")
    @classmethod
    def _ordered(cls, v: list[str]) -> list[str]:
        idx = [STAGES.index(s) for s in v]
        if idx != sorted(idx) or len(set(idx)) != len(idx):
            raise ValueError(f"stages must be unique and in pipeline order {list(STAGES)}")
        return v


class CaptureConfig(_Strict):
    backend: Literal["soapy", "rtltcp", "file_replay"] = "file_replay"
    device: str = ""  # Soapy device string, e.g. "driver=hackrf"; rtl_tcp "host:port"
    source_path: Path | None = None  # file_replay: recorded .cf32 (complex64 interleaved)
    center_freq_hz: float | None = None  # None => harmonic * pixel clock
    sample_rate_sps: float = 2.4e6
    gain: float | Literal["auto"] = "auto"
    duration_s: float | None = None  # None => whole replay file
    harmonic: int = Field(3, ge=1)
    chunk_samples: int = Field(1 << 18, gt=0)
    realtime: bool = False  # file_replay: pace reads at sample_rate (off for CI)


class TargetConfig(_Strict):
    resolution: tuple[int, int] = (640, 480)  # active (width, height)
    refresh_hz: float = 60.0
    # Total raster incl. blanking. Pin these (do not expect to discover them, roadmap 3.3).
    # 640x480@60: 800x525, 1080p60: 2200x1125.
    h_total: int = 800
    v_total: int = 525
    pixel_clock_hz: float | None = None  # None => h_total * v_total * refresh_hz

    @model_validator(mode="after")
    def _totals(self) -> TargetConfig:
        w, h = self.resolution
        if self.h_total < w or self.v_total < h:
            raise ValueError("h_total/v_total must be >= active resolution")
        return self

    @property
    def pixel_clock(self) -> float:
        return self.pixel_clock_hz or self.h_total * self.v_total * self.refresh_hz

    @property
    def line_rate_hz(self) -> float:
        return self.pixel_clock / self.h_total


class RasterConfig(_Strict):
    # builtin       : naive offline numpy rasterizer from IQ (dev/CI; assumes pinned timing, no sync)
    # gr_tempest    : wrap deep-tempest's gr-tempest fork (offline-from-IQ). Not wired in Phase A.
    # import_frames : pass-through import of frames already rastered by TempestSDR / gr-tempest
    method: Literal["builtin", "gr_tempest", "import_frames"] = "builtin"
    output: Literal["complex", "magnitude"] = "complex"
    width: int | None = None  # output columns; None => target width
    h_offset_px: float = 0.0  # where the active area starts within a line (pixels)
    v_offset_lines: int = 0
    max_frames: int | None = None
    frames_dir: Path | None = None  # import_frames source (.npy or .png)
    gr_tempest_cmd: list[str] | None = None  # gr_tempest: argv template ({iq}, {out})


class StackConfig(_Strict):
    latency_budget_s: float = Field(2.5, gt=0)  # LIVE-ONLY accuracy-vs-delay slider
    n_frames: int | Literal["auto"] = "auto"  # PIN an int for replay/CI/eval
    downstream_estimate_s: float = Field(0.0, ge=0)  # budget reserved for later stages
    early_stop: bool = True  # auto mode only: stop at the sqrt(N) knee
    early_stop_threshold: float = Field(0.02, gt=0)
    min_frames: int = Field(3, ge=1)
    align: Literal["ecc", "fft_xcorr", "none"] = "ecc"
    align_downscale: int = Field(1, ge=1)  # estimate shift on a downscaled frame
    ecc_iterations: int = Field(50, ge=1)
    combine: Literal["mean", "median", "sigma_clip"] = "sigma_clip"
    sigma: float = Field(3.0, gt=0)
    scene_change_reset: bool = True
    # Tile-wise excess residual over the running noise floor; see stack/scene.py.
    scene_change_threshold: float = Field(0.15, gt=0)
    scene_change_grid: tuple[int, int] = (8, 8)  # tiles (cols, rows)
    scene_change_min_tiles: float = Field(0.25, gt=0, le=1)  # fraction of tiles that must fire
    scene_change_confirm: int = Field(2, ge=1)  # consecutive frames (hysteresis)
    scene_change_ignore: list[tuple[int, int, int, int]] = Field(default_factory=list)  # x,y,w,h
    primary_segment: Literal["longest", "last"] = "longest"


# ---- Reserved sections (Phase B+). Parsed + validated now so configs do not churn later. ----
class RestoreConfig(_Strict):
    model: Literal["drunet", "nafnet"] = "drunet"
    checkpoint: Path | None = None
    channels: Literal[1, 2] = 1  # 2 => complex path; 1 => magnitude-only


class ClassifyConfig(_Strict):
    enabled: bool = False
    model: str = "convnext_tiny"
    checkpoint: Path | None = None
    classes: list[str] = Field(default_factory=lambda: ["vscode", "terminal", "browser"])


class ColorizeConfig(_Strict):
    mode: Literal["prior", "physics", "diffusion", "none"] = "prior"


class UpscaleConfig(_Strict):
    method: Literal["realesrgan", "hat", "bicubic", "none"] = "bicubic"
    scale: int = Field(2, ge=1)


class ReportConfig(_Strict):
    evidence_only: bool = True


class Config(_Strict):
    run: RunConfig = Field(default_factory=RunConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    raster: RasterConfig = Field(default_factory=RasterConfig)
    target: TargetConfig = Field(default_factory=TargetConfig)
    stack: StackConfig = Field(default_factory=StackConfig)
    restore: RestoreConfig = Field(default_factory=RestoreConfig)
    classify: ClassifyConfig = Field(default_factory=ClassifyConfig)
    colorize: ColorizeConfig = Field(default_factory=ColorizeConfig)
    upscale: UpscaleConfig = Field(default_factory=UpscaleConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)

    @property
    def deterministic(self) -> bool:
        """Budget-driven stacking is wall-clock driven, so live-only (roadmap 7.3)."""
        return self.stack.n_frames != "auto" or "stack" not in self.run.stages

    def warnings(self) -> list[str]:
        out: list[str] = []
        if self.capture.backend == "file_replay" and self.stack.n_frames == "auto":
            out.append(
                "stack.n_frames=auto on a replay is wall-clock driven and NOT reproducible; "
                "pin an int for replay/CI/eval (roadmap 7.3). Stack cache disabled."
            )
        if self.raster.output == "complex" and self.raster.method == "gr_tempest":
            out.append("complex raster needs deep-tempest's gr-tempest fork, not stock gr-tempest.")
        return out


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    """Load YAML and apply dotted overrides. Relative paths resolve against the CWD (repo root)."""
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    for dotted, value in (overrides or {}).items():
        node = data
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return Config.model_validate(data)


def dump_config(cfg: Config) -> dict:
    return cfg.model_dump(mode="json")
