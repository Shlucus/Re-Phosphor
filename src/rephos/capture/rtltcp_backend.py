"""RtlTcpBackend: offloaded radio head over rtl_tcp / SoapyRemote. Not built yet.

SECURITY: rtl_tcp is UNAUTHENTICATED. This backend must default to a localhost endpoint reached
through an SSH `-L` or WireGuard tunnel. Never connect to (or run the head on) a 0.0.0.0 bind on a
client network: that is a self-inflicted finding.
"""

from __future__ import annotations

DEFAULT_ENDPOINT = "127.0.0.1:1234"  # tunnel end, never a raw LAN address


class RtlTcpBackend:
    def __init__(self) -> None:
        raise NotImplementedError(
            "The rtltcp backend is not built yet. "
            "Use backend=file_replay (no radio) or soapy (local radio)."
        )
