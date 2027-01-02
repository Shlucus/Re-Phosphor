from __future__ import annotations

from pathlib import Path

import pytest

from rephos.capture.synthetic import make_tiny_sample
from rephos.config import load_config

REPO = Path(__file__).resolve().parents[1]
FILE_REPLAY = REPO / "configs" / "file_replay.yaml"


@pytest.fixture(autouse=True)
def own_settings(tmp_path, monkeypatch):
    """No test reads or changes the settings of whoever runs them."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


@pytest.fixture(scope="session")
def tiny_sample(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("samples") / "tiny.cf32"
    make_tiny_sample(p)
    return p


@pytest.fixture(scope="session")
def scene_sample(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("samples") / "scene.cf32"
    make_tiny_sample(p, scene_changes=[15])
    return p


@pytest.fixture
def make_cfg(tmp_path, tiny_sample):
    def _make(source: Path | None = None, **overrides):
        ov = {"capture.source_path": str(source or tiny_sample),
              "run.runs_dir": str(tmp_path / "runs")}
        ov.update(overrides)
        return load_config(FILE_REPLAY, ov)

    return _make


def quiet(*_a, **_k):
    pass
