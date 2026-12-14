"""SoapyBackend: one backend, many radios (RTL-SDR, HackRF, USRP, ...) via SoapySDR (roadmap 4.2).

PHASE C. Written against the SoapySDR Python API but NOT yet exercised on hardware; treat as
untested until the Phase A physical reality check. Install: `python3-soapysdr` + modules (Linux)
or PothosSDR on PATH (Windows) or conda-forge `soapysdr`.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from rephos.capture.base import DeviceInfo
from rephos.config import CaptureConfig


def _soapy():
    try:
        import SoapySDR  # type: ignore

        return SoapySDR
    except ImportError as e:  # pragma: no cover - depends on system install
        raise RuntimeError(
            "SoapySDR Python bindings not found. Install python3-soapysdr (apt), "
            "conda-forge soapysdr, or PothosSDR (Windows)."
        ) from e


class SoapyBackend:
    def __init__(self) -> None:
        self._dev = None
        self._stream = None
        self._cfg: CaptureConfig | None = None
        self._info: DeviceInfo | None = None

    @property
    def info(self) -> DeviceInfo | None:
        return self._info

    def list_devices(self) -> list[DeviceInfo]:
        S = _soapy()
        out = []
        for args in S.Device.enumerate():
            d = dict(args)
            out.append(DeviceInfo(selector=",".join(f"{k}={v}" for k, v in d.items()),
                                  driver=d.get("driver", ""), label=d.get("label", "")))
        return out

    def open(self, selector: str, cfg: CaptureConfig) -> None:
        S = _soapy()
        self._cfg = cfg
        self._dev = S.Device(selector)
        rx = S.SOAPY_SDR_RX
        rates = self._dev.getSampleRateRange(rx, 0)
        freqs = self._dev.getFrequencyRange(rx, 0)
        bws = self._dev.getBandwidthRange(rx, 0)
        self._info = DeviceInfo(
            selector=selector,
            driver=self._dev.getDriverKey(),
            label=self._dev.getHardwareKey(),
            sample_rate_range=(min(r.minimum() for r in rates), max(r.maximum() for r in rates)),
            freq_range=(min(f.minimum() for f in freqs), max(f.maximum() for f in freqs)),
            max_bandwidth=max((b.maximum() for b in bws), default=0.0)
            or max(r.maximum() for r in rates),
            tuner=str(self._dev.getHardwareInfo().get("tuner", "")),
        )

    def set_center_freq(self, hz: float) -> None:
        self._dev.setFrequency(_soapy().SOAPY_SDR_RX, 0, hz)

    def set_sample_rate(self, sps: float) -> None:
        self._dev.setSampleRate(_soapy().SOAPY_SDR_RX, 0, sps)

    def set_gain(self, db: float | str) -> None:
        rx = _soapy().SOAPY_SDR_RX
        if db == "auto":
            self._dev.setGainMode(rx, 0, True)
        else:
            self._dev.setGainMode(rx, 0, False)
            self._dev.setGain(rx, 0, float(db))

    def _ensure_stream(self) -> None:
        if self._stream is None:
            S = _soapy()
            self._stream = self._dev.setupStream(S.SOAPY_SDR_RX, S.SOAPY_SDR_CF32)
            self._dev.activateStream(self._stream)

    def read_iq(self, n_samples: int) -> np.ndarray:
        self._ensure_stream()
        buf = np.empty(n_samples, np.complex64)
        got = 0
        while got < n_samples:
            sr = self._dev.readStream(self._stream, [buf[got:]], n_samples - got, timeoutUs=1_000_000)
            if sr.ret <= 0:
                raise RuntimeError(f"readStream error {sr.ret}")
            got += sr.ret
        return buf

    def stream_iq(self) -> Iterator[np.ndarray]:
        assert self._cfg is not None
        while True:
            yield self.read_iq(self._cfg.chunk_samples)

    def close(self) -> None:
        if self._stream is not None:
            self._dev.deactivateStream(self._stream)
            self._dev.closeStream(self._stream)
            self._stream = None
        self._dev = None
