"""Stage 0 - CAPTURE: backend -> capture.cf32 + capture_meta.json (roadmap 7.1)."""

from __future__ import annotations

from rephos.capture.base import get_backend
from rephos.capture.resolution import center_freq, resolution_report
from rephos.config import Config
from rephos.io_utils import sha256_file, write_iq
from rephos.pipeline import LEGAL_NOTICE, StageContext, StageResult


class CaptureStage:
    name = "capture"
    version = "0.1.0"

    def params(self, cfg: Config) -> dict:
        c = cfg.capture.model_dump(mode="json", exclude={"realtime", "chunk_samples"})
        c["center_freq_hz"] = center_freq(cfg)
        return c

    def input_hashes(self, ctx: StageContext) -> list[str]:
        c = ctx.cfg.capture
        if c.backend == "file_replay" and c.source_path and c.source_path.is_file():
            return [sha256_file(c.source_path)]
        return []  # live radio: no input to hash; output IQ hash is the chain-of-custody anchor

    def run(self, ctx: StageContext) -> StageResult:
        cfg, c = ctx.cfg, ctx.cfg.capture
        be = get_backend(c.backend)
        selector = str(c.source_path) if c.backend == "file_replay" else c.device
        be.open(selector, c)
        try:
            be.set_sample_rate(c.sample_rate_sps)
            be.set_center_freq(center_freq(cfg))
            be.set_gain(c.gain)
            info = be.info
            report = resolution_report(cfg, info.max_bandwidth if info else None)
            limit = int(c.duration_s * c.sample_rate_sps) if c.duration_s else None

            def blocks():
                got = 0
                for b in be.stream_iq():
                    if limit is not None and got + b.size >= limit:
                        yield b[: limit - got]
                        return
                    got += b.size
                    yield b

            out = ctx.out_dir / "capture.cf32"
            n = write_iq(out, blocks())
        finally:
            be.close()
        live = c.backend != "file_replay"
        return StageResult(
            outputs=[out],
            notes="file replay" if not live else "live capture",
            deterministic=not live,
            extra={
                "iq_sha256": sha256_file(out),
                "n_samples": n,
                "duration_s": n / c.sample_rate_sps,
                "sample_rate_sps": c.sample_rate_sps,
                "center_freq_hz": center_freq(cfg),
                "device": info.to_dict() if info else None,
                "resolution": report.to_dict(),
                "legal_notice": LEGAL_NOTICE,
            },
        )
