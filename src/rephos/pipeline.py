"""Stage orchestrator: ordering, hash-checked caching, sidecars, run manifest.

Each stage is a pure function of (input dir + config): it reads the previous stage's output dir,
writes its own dir, and emits `<stage>_meta.json`. Re-running with unchanged inputs + config is a
no-op. Every invocation writes `run_manifest.json` (config snapshot, git SHA, input hashes, seed).
"""

from __future__ import annotations

import platform
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np
import yaml

from rephos import __version__
from rephos.config import STAGES, Config, dump_config
from rephos.io_utils import (
    git_sha,
    read_json,
    sha256_file,
    sha256_json,
    sidecar_path,
    write_json,
    write_sidecar,
)

LEGAL_NOTICE = (
    "Capture only on equipment you own or under an explicit, written-authorized engagement. "
    "Capturing any other screen's emanations is interception."
)


@dataclass
class StageContext:
    cfg: Config
    run_dir: Path
    out_dir: Path
    in_dir: Path | None
    prev_meta: dict | None
    rng: np.random.Generator
    clock: Callable[[], float] = time.monotonic  # injectable for budget-mode tests

    def prev_outputs(self, suffix: str) -> list[Path]:
        if not self.prev_meta or self.in_dir is None:
            return []
        return [self.in_dir / o["path"] for o in self.prev_meta["outputs"]
                if o["path"].endswith(suffix)]


@dataclass
class StageResult:
    outputs: list[Path]  # primary artifacts (hashed into the sidecar)
    notes: str = ""
    extra: dict = field(default_factory=dict)
    deterministic: bool = True


class Stage(Protocol):
    name: str
    version: str

    def params(self, cfg: Config) -> dict: ...
    def input_hashes(self, ctx: StageContext) -> list[str]: ...
    def run(self, ctx: StageContext) -> StageResult: ...


_PLANNED = {
    "transcribe": "post-G1 (reserved hook; never in the PoC)",
    "classify": "Phase D",
    "colorize": "Phase D",
    "upscale": "Phase D",
    "report": "Phase D",
}


def get_stage(name: str) -> Stage:
    if name == "capture":
        from rephos.capture.stage import CaptureStage

        return CaptureStage()
    if name == "raster":
        from rephos.raster.tempestsdr_adapter import RasterStage

        return RasterStage()
    if name == "stack":
        from rephos.stack.stage import StackStage

        return StackStage()
    if name == "restore":
        from rephos.restore.stage import RestoreStage

        return RestoreStage()
    raise NotImplementedError(f"stage {name!r} is not built yet: {_PLANNED.get(name, '?')}")


def code_hash() -> str:
    """SHA-256 over the package source, so a code change invalidates the cache even if a
    stage's `version` string was not bumped."""
    root = Path(__file__).resolve().parent
    return sha256_json({str(p.relative_to(root)): sha256_file(p)
                        for p in sorted(root.rglob("*.py"))})


def stage_dir(run_dir: Path, name: str) -> Path:
    return run_dir / f"{STAGES.index(name):02d}_{name}"


def _cache_hit(out_dir: Path, name: str, key: str) -> dict | None:
    sc = sidecar_path(out_dir, name)
    if not sc.is_file():
        return None
    meta = read_json(sc)
    if meta.get("cache_key") != key:
        return None
    for o in meta["outputs"]:
        p = out_dir / o["path"]
        if not p.is_file() or sha256_file(p) != o["sha256"]:
            return None
    return meta


class Pipeline:
    def __init__(self, cfg: Config, clock: Callable[[], float] = time.monotonic,
                 log: Callable[[str], None] = print) -> None:
        self.cfg = cfg
        self.clock = clock
        self.log = log
        self.run_dir = Path(cfg.run.runs_dir) / cfg.run.name

    def run(self, stages: list[str] | None = None, force: bool = False) -> dict:
        cfg = self.cfg
        stages = list(stages or cfg.run.stages)
        for s in stages:
            if s not in cfg.run.stages:
                raise ValueError(f"stage {s!r} is not enabled in run.stages")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for w in cfg.warnings():
            self.log(f"WARNING: {w}")

        manifest = {
            "rephos_version": __version__,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": git_sha(Path(__file__).resolve().parent),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "seed": cfg.run.seed,
            "config_sha256": sha256_json(dump_config(cfg)),
            "code_sha256": code_hash(),
            "deterministic": cfg.deterministic,
            "warnings": cfg.warnings(),
            "legal_notice": LEGAL_NOTICE,
            "stages": [],
        }
        (self.run_dir / "config.snapshot.yaml").write_text(
            yaml.safe_dump(dump_config(cfg), sort_keys=False))

        # Resolve the input dir for the first requested stage from the enabled stage order.
        order = cfg.run.stages
        first = order.index(stages[0])
        prev_dir = stage_dir(self.run_dir, order[first - 1]) if first > 0 else None
        prev_meta = None
        if prev_dir is not None:
            sc = sidecar_path(prev_dir, order[first - 1])
            if not sc.is_file():
                raise FileNotFoundError(f"{sc} missing: run stage {order[first - 1]!r} first")
            prev_meta = read_json(sc)

        for name in stages:
            stage = get_stage(name)
            out_dir = stage_dir(self.run_dir, name)
            ctx = StageContext(cfg, self.run_dir, out_dir, prev_dir, prev_meta,
                               np.random.default_rng(cfg.run.seed), self.clock)
            in_hashes = stage.input_hashes(ctx)
            params = stage.params(cfg)
            key = sha256_json({"stage": name, "version": stage.version, "params": params,
                               "inputs": in_hashes, "seed": cfg.run.seed,
                               "code": manifest["code_sha256"]})
            meta = None if force else _cache_hit(out_dir, name, key)
            status = "cached"
            if meta is None:
                if out_dir.exists():
                    shutil.rmtree(out_dir)
                out_dir.mkdir(parents=True)
                t0 = time.perf_counter()
                res = stage.run(ctx)
                dt = time.perf_counter() - t0
                meta = write_sidecar(
                    out_dir, name, stage.version, in_hashes, params, dt, res.outputs, res.notes,
                    cache_key=key if res.deterministic else None,
                    extra={"deterministic": res.deterministic, **res.extra},
                )
                status = "ran"
            self.log(f"[{name}] {status} -> {out_dir}")
            manifest["stages"].append({"stage": name, "status": status, "dir": str(out_dir),
                                       "input_hashes": in_hashes, "cache_key": meta["cache_key"],
                                       "timing_s": meta["timing_s"]})
            prev_dir, prev_meta = out_dir, meta

        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(self.run_dir / "run_manifest.json", manifest)
        return manifest
