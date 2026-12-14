"""Resolution math + capability warnings (roadmap 4.3, 6.4, 7.0).

Horizontal resolution is fixed at capture by RF bandwidth. Stacking and restoration raise SNR;
they cannot recover horizontal detail beyond the captured band. Surface this BEFORE capture.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from rephos.config import Config


@dataclass
class ResolutionReport:
    pixel_clock_hz: float
    line_rate_hz: float
    sample_rate_sps: float
    samples_per_line: float
    px_per_element: float  # active pixels smeared into one resolvable element
    center_freq_hz: float
    harmonic: int
    tier: str
    warnings: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def center_freq(cfg: Config) -> float:
    return cfg.capture.center_freq_hz or cfg.capture.harmonic * cfg.target.pixel_clock


def resolution_report(cfg: Config, max_bandwidth: float | None = None) -> ResolutionReport:
    t, c = cfg.target, cfg.capture
    bw = min(c.sample_rate_sps, max_bandwidth) if max_bandwidth else c.sample_rate_sps
    spl = bw / t.line_rate_hz
    ppe = t.pixel_clock / bw
    if ppe <= 3.5:
        tier = "body-text tier (B200mini-class)"
    elif ppe <= 10:
        tier = "layout + large text; medium partial; body text below capture Nyquist (HackRF-class)"
    else:
        tier = "layout / very large text only (RTL-SDR-class); develop at 480p"
    warns = []
    if max_bandwidth and c.sample_rate_sps > max_bandwidth:
        warns.append(f"sample_rate {c.sample_rate_sps:.3g} exceeds device max bandwidth "
                     f"{max_bandwidth:.3g}; clamped for the math.")
    if ppe > 6:
        warns.append(f"~{ppe:.1f} px per resolvable element: body glyphs (~6-8 px wide, ~1 px "
                     "strokes) are NOT recoverable at this bandwidth. No model can fix this.")
    fc = center_freq(cfg)
    if not 300e6 <= fc <= 800e6:
        warns.append(f"center freq {fc/1e6:.1f} MHz is outside the usual ~300-800 MHz harmonic "
                     "window; check capture.harmonic.")
    return ResolutionReport(t.pixel_clock, t.line_rate_hz, bw, spl, ppe, fc, c.harmonic, tier, warns)
