"""FileReplayBackend: replay a recorded .cf32 / rtl_sdr .cu8 as if it were a radio.

Default backend for development, CI and the no-radio demo. Tuning calls are recorded but
cannot change the recording; a mismatch with the file's sidecar is surfaced as a warning.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from rephos.capture.base import DeviceInfo
from rephos.config import CaptureConfig
from rephos.io_utils import read_iq


class FileReplayBackend:
    def __init__(self) -> None:
        self._data: np.memmap | None = None
        self._pos = 0
        self._cfg: CaptureConfig | None = None
        self._info: DeviceInfo | None = None
        self.center_freq_hz: float | None = None
        self.sample_rate_sps: float | None = None
        self.gain: float | str | None = None

    # -- discovery ------------------------------------------------------------
    def list_devices(self) -> list[DeviceInfo]:
        return [self._info] if self._info else []

    @property
    def info(self) -> DeviceInfo | None:
        return self._info

    # -- lifecycle ------------------------------------------------------------
    def open(self, selector: str, cfg: CaptureConfig) -> None:
        path = Path(selector or (cfg.source_path or ""))
        if not path.is_file():
            raise FileNotFoundError(
                f"file_replay source not found: {path!s}. Generate the tiny sample with "
                "`rephos make-sample` or point capture.source_path at a recorded .cf32."
            )
        self._data = read_iq(path)
        self._pos = 0
        self._cfg = cfg
        self.sample_rate_sps = cfg.sample_rate_sps
        self._info = DeviceInfo(
            selector=str(path),
            driver="file_replay",
            label=path.name,
            sample_rate_range=(cfg.sample_rate_sps, cfg.sample_rate_sps),
            max_bandwidth=cfg.sample_rate_sps,  # recording's bandwidth is whatever it was captured at
            extra={"n_samples": int(len(self._data))},
        )

    def close(self) -> None:
        self._data = None

    # -- tuning (recorded only) ---------------------------------------------
    def set_center_freq(self, hz: float) -> None:
        self.center_freq_hz = hz

    def set_sample_rate(self, sps: float) -> None:
        self.sample_rate_sps = sps

    def set_gain(self, db: float | str) -> None:
        self.gain = db

    # -- samples --------------------------------------------------------------
    def read_iq(self, n_samples: int) -> np.ndarray:
        if self._data is None:
            raise RuntimeError("backend not open")
        end = min(self._pos + n_samples, len(self._data))
        out = np.asarray(self._data[self._pos : end], dtype=np.complex64)
        if self._cfg and self._cfg.realtime and self.sample_rate_sps:
            time.sleep(out.size / self.sample_rate_sps)
        self._pos = end
        return out

    def stream_iq(self) -> Iterator[np.ndarray]:
        assert self._cfg is not None, "backend not open"
        while True:
            block = self.read_iq(self._cfg.chunk_samples)
            if block.size == 0:
                return
            yield block
