"""The two slow steps of dp_comb.py on a graphics card (needs torch)."""

from __future__ import annotations

import numpy as np
import torch
from dp_link import PERIOD, RESET_LINES


def maps(iq, mode, fs, ppm, wide, slopes, group, ref, size, level, device):
    """Same as dp_comb.maps(), one tensor per slope. `ref`: conjugate lines, 2 * (size + wide) long."""
    period = PERIOD / (mode.symbol_rate * (1 + ppm * 1e-6)) * fs
    reset = RESET_LINES * mode.h_total / mode.pixel_clock * fs * (1 + np.mean(slopes) * 1e-6)
    blocks, places = int(reset // period), int(round(reset))
    groups, shifts = int((len(iq) - 3 * size) / reset) // group, 4 * wide + 1
    source, known = np.zeros(places, np.int64), np.zeros(places, np.float32)
    for b in range(blocks):
        at = np.round(np.arange(size) + b * period).astype(int)
        source[at[at < places]] = (b * size + np.arange(size))[at < places]
        known[at[at < places]] = 1
    source, known = torch.from_numpy(source).to(device), torch.from_numpy(known).to(device)
    late = np.arange(group) - group / 2
    late = np.round(late * reset * (np.asarray(slopes)[:, None] - np.mean(slopes)) * 1e-6).astype(int)
    scale = torch.sqrt((blocks - torch.arange(blocks, device=device)) * float(group))[:, None]
    turn = np.exp(-1j * np.pi * np.arange(size) / size).astype(np.complex64)
    out = [torch.zeros((shifts, groups, places), dtype=torch.uint8, device=device) for _ in slopes]
    refs = torch.from_numpy(np.ascontiguousarray(ref)).to(device).unfold(0, size, 1)
    row = np.arange(shifts)
    shift, odd = np.divmod(row - 2 * wide, 2)
    first = size // 2 + wide - shift

    for g in range(groups):
        a = (np.arange(blocks) * period)[:, None] + (g * group + np.arange(group)) * reset
        x = iq[np.round(a).astype(int)[..., None] + np.arange(size)]
        x = torch.from_numpy(x / np.sqrt((np.abs(x) ** 2).mean(2, keepdims=True))).to(device)
        for half in (0, 1):
            y = x * torch.from_numpy(turn).to(device) if half else x
            spec = torch.fft.fftshift(torch.fft.fft(y), dim=-1)
            for rows in np.array_split(row[odd == half], max(1, int(np.sum(odd == half)) // 16)):
                r = refs[torch.from_numpy(first[rows]).to(device)]
                power = torch.fft.ifft(spec[None] * r[:, None, None]).abs().square()
                where = torch.from_numpy(rows).to(device)
                for j, lates in enumerate(late):
                    total = sum(
                        torch.roll(power[:, :, np.flatnonzero(lates == n)].sum(2), -int(n), -1)
                        for n in np.unique(lates)
                    )
                    total = (total / total.mean(2, keepdim=True) - 1) * group
                    total = total.flip(1).cumsum(1).flip(1) / scale
                    line = total.flatten(1)[:, source] * known
                    line = line + 0.5 * (line.roll(1, 1) + line.roll(-1, 1))
                    line = line * (level / line.std(1, keepdim=True)) + 100
                    out[j][where, g] = line.clamp(0, 255).to(torch.uint8)
    return out, group * reset


def teeth(stored, step, combs, fine, device):
    """Same as dp_comb.teeth(), for `combs` = (swing rate, middle tooth, rows)."""
    shifts, groups, places = stored.shape
    longest = max(len(c[2]) for c in combs)
    index = np.full((len(combs), longest), shifts)  # one empty row at the end
    for k, c in enumerate(combs):
        index[k, : len(c[2])] = c[2]
    index, best = torch.from_numpy(index).to(device), (0.0,)
    for p in fine:
        total = torch.zeros((shifts + 1, places), device=device)
        for g in range(groups):
            total[:shifts] += stored[:, g].roll(-(int(round(g * step * p * 1e-6)) % places), 1)
        for a in range(0, len(combs), 32):
            x = total[index[a : a + 32]].sum(1)
            z = (x.amax(1) - x.mean(1)) / x.std(1)
            k = int(z.argmax())
            if float(z[k]) > best[0]:
                best = (
                    float(z[k]),
                    float(combs[a + k][0]),
                    combs[a + k][1],
                    int(x[k].argmax()),
                    float(p),
                )
    return best
