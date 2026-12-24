"""Live view: lock to the target's clock and show a picture averaged as the screen allows."""

from importlib import import_module

_FROM = {"LiveFolder": "folder", "active_view": "folder", "estimate_line_rate": "folder",
         "LiveConfig": "run", "run_clear": "run", "run_live": "run", "view_shape": "run"}
__all__ = sorted(_FROM)


def __getattr__(name: str):
    """Loaded when first used: the window opens before the maths libraries are in."""
    if name in _FROM:
        return getattr(import_module(f"{__name__}.{_FROM[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
