"""Re-Phosphor: TEMPEST / van Eck HDMI screen reconstruction.

capture -> raster -> stack -> restore -> classify -> colorize -> upscale -> report.
Authorized use only: capture your own equipment or a written-authorized engagement asset.
"""

__version__ = "0.1.0"

STAGES: tuple[str, ...] = (
    "capture",
    "raster",
    "stack",
    "restore",
    "transcribe",  # RESERVED post-G1 hook; never runs in the PoC
    "classify",
    "colorize",
    "upscale",
    "report",
)

LEGAL_NOTICE = (
    "Capture only on equipment you own or under an explicit, written-authorized engagement. "
    "Capturing any other screen's emanations is interception."
)
