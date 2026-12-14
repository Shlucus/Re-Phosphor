"""RESERVED post-G1 hook (roadmap 3.4): signal/frame -> text with per-character confidence.

NOT built for the PoC. Only the output contract is defined here so REPORT can accept it later
without a refactor. Guardrail bound to the interface: every re-rendered character carries its
confidence to the pixels, and any composite is watermarked as reconstructed.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

RECONSTRUCTED_WATERMARK = "RECONSTRUCTED - not a literal capture"


class TextBox(BaseModel):
    box: tuple[int, int, int, int]  # x, y, w, h in restored-frame pixels
    text: str
    char_confidences: list[float] = Field(description="one per character, 0..1")
    nbest: list[str] = Field(default_factory=list)
    font_hint: str | None = None

    @model_validator(mode="after")
    def _per_char(self) -> TextBox:
        if len(self.char_confidences) != len(self.text):
            raise ValueError("char_confidences must have exactly one value per character")
        if any(not 0.0 <= c <= 1.0 for c in self.char_confidences):
            raise ValueError("confidences must be in [0, 1]")
        return self


class SemanticResult(BaseModel):
    """Contract for semantic.json (roadmap 3.4)."""

    boxes: list[TextBox] = Field(default_factory=list)
    watermark: str = RECONSTRUCTED_WATERMARK
