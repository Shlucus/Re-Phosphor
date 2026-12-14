"""DRUNet (UNetRes) for inference, compatible with Deep-TEMPEST's released checkpoints.

Architecture after KAIR's `UNetRes` (Kai Zhang, MIT licence, github.com/cszn/KAIR), which
Deep-TEMPEST trains with: in_nc=2 (I and Q of a complex raster), out_nc=1, nc=[64,128,256,512],
nb=4, ReLU, strided-conv down, transposed-conv up, no bias. Parameter names match KAIR's
(`m_head.weight`, `m_down1.0.res.0.weight`, ...) so a checkpoint loads with `strict=True`.

The layout is inferred from the checkpoint itself (channel counts, widths, block count, bias),
so a magnitude-only or wider fine-tune loads without config changes.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from torch import nn


class ResBlock(nn.Module):
    def __init__(self, c: int, bias: bool) -> None:
        super().__init__()
        self.res = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=bias), nn.ReLU(inplace=True),
                                 nn.Conv2d(c, c, 3, 1, 1, bias=bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.res(x)


def _down(c: int, cn: int, nb: int, bias: bool) -> nn.Sequential:
    return nn.Sequential(*[ResBlock(c, bias) for _ in range(nb)],
                         nn.Conv2d(c, cn, 2, 2, 0, bias=bias))


def _up(c: int, cn: int, nb: int, bias: bool) -> nn.Sequential:
    return nn.Sequential(nn.ConvTranspose2d(c, cn, 2, 2, 0, bias=bias),
                         *[ResBlock(cn, bias) for _ in range(nb)])


class UNetRes(nn.Module):
    def __init__(self, in_nc: int = 2, out_nc: int = 1, nc: tuple[int, ...] = (64, 128, 256, 512),
                 nb: int = 4, bias: bool = False) -> None:
        super().__init__()
        self.in_nc, self.out_nc = in_nc, out_nc
        self.m_head = nn.Conv2d(in_nc, nc[0], 3, 1, 1, bias=bias)
        self.m_down1 = _down(nc[0], nc[1], nb, bias)
        self.m_down2 = _down(nc[1], nc[2], nb, bias)
        self.m_down3 = _down(nc[2], nc[3], nb, bias)
        self.m_body = nn.Sequential(*[ResBlock(nc[3], bias) for _ in range(nb)])
        self.m_up3 = _up(nc[3], nc[2], nb, bias)
        self.m_up2 = _up(nc[2], nc[1], nb, bias)
        self.m_up1 = _up(nc[1], nc[0], nb, bias)
        self.m_tail = nn.Conv2d(nc[0], out_nc, 3, 1, 1, bias=bias)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        h, w = x0.shape[-2:]
        pb, pr = (-h) % 8, (-w) % 8  # three 2x downsamples: pad to a multiple of 8
        x0 = nn.functional.pad(x0, (0, pr, 0, pb), mode="replicate")
        x1 = self.m_head(x0)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body(x4)
        x = self.m_up3(x + x4)
        x = self.m_up2(x + x3)
        x = self.m_up1(x + x2)
        x = self.m_tail(x + x1)
        return x[..., :h, :w]


def _state_dict(obj) -> dict[str, torch.Tensor]:
    for key in ("params", "params_ema", "state_dict", "model", "netG"):
        if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
            obj = obj[key]
    return {k.removeprefix("module."): v for k, v in obj.items()}


def infer_layout(sd: dict[str, torch.Tensor]) -> dict:
    """Recover UNetRes constructor args from a state dict."""
    try:
        head, tail = sd["m_head.weight"], sd["m_tail.weight"]
        nc = (head.shape[0], sd["m_down2.0.res.0.weight"].shape[0],
              sd["m_down3.0.res.0.weight"].shape[0], sd["m_body.0.res.0.weight"].shape[0])
    except KeyError as e:
        raise ValueError(f"not a DRUNet/UNetRes checkpoint (missing {e})") from None
    nb = len({int(m.group(1)) for k in sd if (m := re.match(r"m_body\.(\d+)\.", k))})
    return {"in_nc": head.shape[1], "out_nc": tail.shape[0], "nc": nc, "nb": nb,
            "bias": "m_head.bias" in sd}


def load_drunet(path: str | Path, device: str = "cpu") -> tuple[UNetRes, dict]:
    obj = torch.load(Path(path), map_location="cpu", weights_only=True)
    sd = _state_dict(obj)
    layout = infer_layout(sd)
    model = UNetRes(**layout)
    model.load_state_dict(sd, strict=True)
    model.eval().requires_grad_(False)
    return model.to(device), layout
