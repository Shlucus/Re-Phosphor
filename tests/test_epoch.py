import numpy as np

from rephos.raster.epoch import EpochFolder, remove_spurs

FS, LINE, VT, NC = 250_000, 12_500.0, 100, 20


def _screen(seed):
    img = np.random.default_rng(seed).choice([1.0, 1.6], (VT // 10, NC // 4))
    return np.kron(img, np.ones((10, 4)))


def _feed(folder, screens, seconds, rate, curve, noise=1.0, seed=0, hop=False, solve_every=5,
          lost=lambda visit: 0):
    """0.1 s pieces of exponential power on a clock that needs a shift of rate * t + curve * t^2 bins."""
    rng = np.random.default_rng(seed)
    n = FS // 10
    for i in range(int(seconds * 10)):
        band = (i // 5) % 2 if hop else 0
        if hop and i % 5 == 0:
            continue  # settling after the hop
        k = np.arange(i * n, (i + 1) * n)
        t = k / FS
        gone = lost(i // 5) if hop else 0
        pos = (k * (LINE * NC / FS) + rate * t + curve * t * t + gone) % (VT * NC)
        img = screens(t[0], band)
        p = img.ravel()[pos.astype(int)] * rng.exponential(noise, n)
        folder.push(p, i * n, band)
        if i % solve_every == solve_every - 1:
            folder.solve()
    folder.solve()
    return folder.rasters()


def _match(raster, img):
    a, b = np.fft.rfft(raster.ravel() - raster.mean()), np.fft.rfft(img.ravel() - img.mean())
    c = np.fft.irfft(a * np.conj(b), img.size)
    return c.max() / np.sqrt((raster - raster.mean()).ravel() @ (raster - raster.mean()).ravel()
                             * ((img - img.mean()).ravel() @ (img - img.mean()).ravel()))


def test_finds_rate_and_curve_of_a_drifting_clock():
    f = EpochFolder(FS, LINE, VT, NC)
    r = _feed(f, lambda t, b: _screen(1), 6, 3.1, 0.12)
    assert abs(f.rate - 3.1) < 0.15 and abs(f.curve - 0.12) < 0.03
    assert _match(r[0], _screen(1)) > 0.9


def test_two_hopping_bands_share_one_clock():
    f = EpochFolder(FS, LINE, VT, NC, bands=2)
    r = _feed(f, lambda t, b: _screen(2 + b), 6, -2.4, 0.05, hop=True)
    assert abs(f.rate + 2 * f.hop + 2.4) < 0.3  # two hops a second: only the sum is certain
    assert _match(r[0], _screen(2)) > 0.85 and _match(r[1], _screen(3)) > 0.85


def test_new_picture_restarts_the_sum_but_not_the_clock():
    f = EpochFolder(FS, LINE, VT, NC)
    r = _feed(f, lambda t, b: _screen(4 if t < 3 else 5), 6, 1.5, 0.0)
    assert f.scene == [1] and abs(f.rate - 1.5) < 0.15
    assert _match(r[0], _screen(5)) > 0.85


def test_one_bad_piece_is_not_a_new_picture():
    """The first piece after a hop can be spoiled while the receiver settles."""
    f = EpochFolder(FS, LINE, VT, NC)
    r = _feed(f, lambda t, b: _screen(5) ** 4 if 3 <= t < 3.1 else _screen(4), 6, 1.5, 0.0)
    assert f.scene == [0]
    assert _match(r[0], _screen(4)) > 0.85


def test_long_runs_forget_old_pieces_and_keep_the_position():
    f = EpochFolder(FS, LINE, VT, NC, window_s=2.0)
    r = _feed(f, lambda t, b: _screen(6), 6, 1.0, 0.1)
    assert f.pieces[-1][0] <= 2.0 and f.scene == [0]
    assert _match(r[0], _screen(6)) > 0.85
    img = _screen(6)
    c = np.fft.irfft(np.fft.rfft(r[0].ravel()) * np.conj(np.fft.rfft(img.ravel() - img.mean())))
    lag = (int(c.argmax()) + 1000) % 2000 - 1000
    assert abs(lag) <= 4  # bins, after moving 9.6


def test_samples_lost_at_hops_are_put_back():
    """Retuning loses 2 bins every time, and 94 more at the seventh hop."""
    f = EpochFolder(FS, LINE, VT, NC, bands=2, hop=2.0)
    r = _feed(f, lambda t, b: _screen(2 + b), 6, 1.2, 0.0, hop=True,
              lost=lambda v: 2 * v + 94 * (v >= 7))
    assert f.scene == [0, 0]
    assert len(f.jumps) == 1 and abs(abs(sum(f.jumps.values())) - 94) <= 2
    assert _match(r[0], _screen(2)) > 0.85 and _match(r[1], _screen(3)) > 0.85


def test_remove_spurs_takes_the_tone_and_leaves_the_picture():
    img = np.kron(_screen(1), np.ones((4, 4)))
    k = np.arange(img.size)
    tone = 0.5 * np.sin(2 * np.pi * 1131 / img.size * k)
    noise = np.random.default_rng(0).normal(0, 0.05, img.shape)
    out = remove_spurs(img + noise + tone.reshape(img.shape))
    assert np.std(out - img) < 0.12 and np.std(tone) > 0.35


def test_the_picture_stays_put_when_a_jump_leaves_the_window():
    f = EpochFolder(FS, LINE, VT, NC, bands=2, hop=2.0, window_s=3.0)
    seen = []

    def lost(v):
        if v in (8, 14):
            f.solve()
            seen.append(f.rasters()[0])
        return 2 * v + 94 * (v >= 5)

    _feed(f, lambda t, b: _screen(2 + b), 8, 0.0, 0.0, hop=True, lost=lost)
    first, last = (np.fft.rfft((x - x.mean()).ravel()) for x in (seen[0], seen[-1]))
    lag = int(np.fft.irfft(last * np.conj(first), f.n).argmax())
    assert f.jumps == {} and min(lag, f.n - lag) <= 3
