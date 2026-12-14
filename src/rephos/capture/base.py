"""CaptureBackend protocol + DeviceInfo (roadmap 4.1, 4.3).

Nothing above the capture layer knows which radio (or file) produced the samples.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from rephos.config import CaptureConfig


@dataclass
class DeviceInfo:
    selector: str
    driver: str
    label: str = ""
    sample_rate_range: tuple[float, float] = (0.0, 0.0)
    freq_range: tuple[float, float] = (0.0, 0.0)
    max_bandwidth: float = 0.0
    tuner: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@runtime_checkable
class CaptureBackend(Protocol):
    def list_devices(self) -> list[DeviceInfo]: ...
    def open(self, selector: str, cfg: CaptureConfig) -> None: ...
    def set_center_freq(self, hz: float) -> None: ...
    def set_sample_rate(self, sps: float) -> None: ...
    def set_gain(self, db: float | str) -> None: ...  # str for "auto"
    def read_iq(self, n_samples: int) -> np.ndarray: ...  # complex64
    def stream_iq(self) -> Iterator[np.ndarray]: ...
    def close(self) -> None: ...

    @property
    def info(self) -> DeviceInfo | None: ...


def get_backend(name: str) -> CaptureBackend:
    """Backend factory. Imports lazily so a missing SoapySDR never breaks file replay."""
    if name == "file_replay":
        from rephos.capture.file_replay_backend import FileReplayBackend

        return FileReplayBackend()
    if name == "soapy":
        from rephos.capture.soapy_backend import SoapyBackend

        return SoapyBackend()
    if name == "rtltcp":
        from rephos.capture.rtltcp_backend import RtlTcpBackend

        return RtlTcpBackend()
    raise ValueError(f"unknown capture backend {name!r}")
