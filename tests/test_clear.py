"""rephos live, waves in step: a leak far below the noise, a wandering receiver, other devices, lost
samples, and a screen that changes, scrolls or stands still."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from rephos.live import LiveConfig, clear, run_clear, still
from rephos.live.folder import cu8_to_complex, finer
from rephos.live.lanes import ahead
from rephos.live.still import CarrierFinder, Rider, find_steady_blanking

FS, FREQ, H = 1.0e6, 280.2e6, 7
HT, VT, W, HGT = 1056, 628, 800, 600


def screen() -> np.ndarray:
    s = np.zeros((HGT, W))
    s[80:250, 100:380] = 1
    s[330:520, 450:700] = 1
    return s


def leak(seconds: float, snr_db: float, seed: int = 0, clock_ppm: float = -4.0, tuner_hz: float = 150.0,
         drift: float = 2.0, wander: float = 1.0, spur: float = 0.0, shows=None) -> np.ndarray:
    """Complex samples of a screen on harmonic H; drift in Hz/s, wander in turns. shows(t) is what
    the screen shows at time t."""
    n = int(FS * seconds)
    t = np.arange(n) / FS
    pclk = 40e6 * (1 + clock_ppm * 1e-6)
    off = drift / 2 * t * t + wander * np.sin(2 * np.pi * 0.7 * t)
    px = pclk * t + off / H + 12345.6                  # turns of the tone at the antenna / H
    frame, px = np.divmod(px, HT * VT)
    y, x = np.divmod(px.astype(np.int64), HT)
    amp = np.full(n, 0.2 + 0.5j)
    act = (x < W) & (y < HGT)
    if shows is None:
        lit = screen()[y[act], x[act]]
    else:
        f, ya, xa = frame[act], y[act], x[act]
        lit, new = np.empty(len(f)), np.flatnonzero(np.diff(f)) + 1
        for a, b in zip([0, *new], [*new, len(f)], strict=True):
            lit[a:b] = shows(f[a] * HT * VT / pclk)[ya[a:b], xa[a:b]]
    amp[act] = np.where(lit > 0, 1.0 - 0.3j, 0.4 + 0.1j)
    turn = (H * pclk - FREQ + tuner_hz) * t + off
    rng = np.random.default_rng(seed)
    noise = 10 ** (-snr_db / 20) / np.sqrt(2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    out = amp * np.exp(2j * np.pi * (turn % 1)) + noise
    if spur:
        out += spur * np.exp(2j * np.pi * ((H * 40e6 - FREQ + 5400.0) * t))
    return out


class Source:
    realtime = False

    def __init__(self, x: np.ndarray, lose: tuple[int, int] | None = None) -> None:
        v = np.empty(2 * len(x), np.float32)
        v[0::2], v[1::2] = x.real, x.imag
        self.data = np.clip(np.round(v * 9 + 127.5), 0, 255).astype(np.uint8)
        self.lose, self.last_gap_bytes = lose, 0

    def chunks(self, nbytes: int):
        for j in range(len(self.data) // nbytes):
            if self.lose and self.lose[0] <= j < self.lose[1]:
                self.last_gap_bytes += nbytes
                continue
            yield self.data[j * nbytes:(j + 1) * nbytes].tobytes()
            self.last_gap_bytes = 0


class Keep:
    def __init__(self) -> None:
        self.frames = []

    def show(self, g: np.ndarray) -> bool:
        self.frames.append(g)
        return True


def match(g: np.ndarray, want: np.ndarray | None = None) -> float:
    cols = np.linspace(0, W, g.shape[1] + 1).astype(int)
    want = np.add.reduceat(screen() if want is None else want, cols[:-1], axis=1) / np.diff(cols)
    return float(np.corrcoef(g.astype(float).ravel(), want.ravel())[0, 1])


def run(x: np.ndarray, **kw) -> tuple:
    keep = Keep()
    folder = run_clear(LiveConfig(rate_sps=FS), Source(x, **kw), [keep], FREQ, log=lambda m: None)
    return folder, keep.frames


def test_picture_far_below_the_noise():
    folder, frames = run(leak(10, -17))
    assert folder.locked and folder.quality > 0.8
    assert match(frames[-1]) > 0.8


def test_lost_samples_do_not_break_it():
    _, frames = run(leak(8, -12), lose=(16, 21))
    assert match(frames[-1]) > 0.8


def test_a_turn_that_all_terms_share_is_not_a_slide():
    """The tone's phase can be off by more and more, from another tone beside it or a new page."""
    folder = still.StillFolder(FS, FREQ, H * 40e6 * (1 - 4e-6) - FREQ + 150, H, HT, VT)
    folder.push(leak(1.2, 0, drift=0.0, wander=0.0).astype(np.complex64))
    folder.solve()
    slide, folder.known = folder.slide, None
    one_side = folder.k.ravel() < 0
    for i, z in enumerate(folder.z):
        z.reshape(-1)[one_side] *= 3                  # as a colour's edges can be
        z.reshape(-1)[folder.k.ravel() != 0] *= np.exp(0.12j * i)
    folder.solve()
    assert folder.slide == pytest.approx(slide, abs=0.3)


def test_noise_alone_does_not_lock():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(int(6 * FS)) + 1j * rng.standard_normal(int(6 * FS))
    folder, _ = run(x)
    assert not folder.locked and folder.quality < 0.4


def test_a_stronger_tone_from_another_device_is_not_taken():
    f = CarrierFinder(FS, FREQ, 40e6, HT)
    x = leak(3, -8, spur=3.0)
    for a in range(3):
        f.push(x[int(a * FS):int((a + 1) * FS)])
    tone, score = f.find()
    assert abs(tone - (H * 40e6 * (1 - 4e-6) - FREQ + 150)) < 15
    assert score > 12


def test_a_tone_stronger_than_all_the_noise_is_taken_out():
    folder, frames = run(leak(5, -12, spur=8.0))
    assert match(frames[-1]) > 0.8


def test_only_tones_of_other_devices_are_taken_out():
    """The picture's own lines are a whole number of frame rates from its tone, however they fall
    on the steps of the spectrum. One of another device can be a few Hz beside such a place."""
    n, rng = 1_500_000, np.random.default_rng(5)
    frame, t = 40e6 / HT / VT, np.arange(n) / FS
    for tone in (-202078.3, -200921.1):
        rate = (FREQ + tone) / (H * 40e6) * frame
        other = tone + 7 * rate - 4
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / 2 ** 0.5
        for f in [tone + k * rate for k in (-3, -2, 0, 3, 4)] + [other]:
            x += 0.2 * np.exp(2j * np.pi * (f * t + rng.random()))
        finder = CarrierFinder(FS, FREQ, 40e6, HT, VT)
        finder.push(x.astype(np.complex64))
        for found in (tone - 8, tone, tone + 8):         # it wanders after it was found
            assert finder.others(found) == pytest.approx([other], abs=1)


def test_a_tone_much_stronger_than_the_leak_is_never_the_picture():
    """Wherever another device's tone falls, now and then that is on a step of the frame rate."""
    n, rng, tone = 1_500_000, np.random.default_rng(6), -201157.5
    rate = (FREQ + tone) / (H * 40e6) * 40e6 / HT / VT
    other, t = tone + 123 * rate - 1.2, np.arange(n) / FS
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / 2 ** 0.5
    for f, size in ((tone, 0.2), (tone + 5 * rate, 0.15), (tone + VT * rate, 0.5), (other, 1.6)):
        x += size * np.exp(2j * np.pi * f * t)
    finder = CarrierFinder(FS, FREQ, 40e6, HT, VT)
    finder.push(x.astype(np.complex64))
    assert finder.others(tone) == pytest.approx([other], abs=1)


def test_bursts_of_noise_are_not_taken_for_changes():
    """What runs off the mains is loud 60 times a second, so on nearly the same lines for a while."""
    x = leak(8, -8)
    rng = np.random.default_rng(11)
    loud = (np.arange(len(x)) / FS * 60.0) % 1 < 0.05
    x[loud] += 2.0 * (rng.standard_normal(loud.sum()) + 1j * rng.standard_normal(loud.sum()))
    folder, frames = run(x)
    assert folder.seconds > 6
    assert float((folder.known < 0.5 * np.median(folder.known)).mean()) < 0.02
    assert match(frames[-1]) > 0.85


def test_a_new_picture_replaces_the_old_one_at_once():
    late = np.roll(screen(), (90, -60), (0, 1))
    _, frames = run(leak(6, 0, shows=lambda t: screen() if t < 4.5 else late))
    before = [match(g) for g in frames]
    assert min(before[-9:-7]) > 0.85
    assert match(frames[-3], late) > 0.85


def test_only_what_changed_starts_again():
    late = screen()
    late[330:520, 450:700] = 0
    folder, _ = run(leak(6, -8, shows=lambda t: screen() if t < 4.0 else late))
    age = np.median(folder.known, axis=1) * folder.usual * folder.beat_s
    assert folder.seconds > 5
    assert (folder.known * folder.usual * folder.beat_s < 2.5).mean() > 0.03
    assert age.max() > 5


def test_scrolling_text_stays_sharp():
    rng = np.random.default_rng(5)
    page = np.zeros((1500, W))
    for y in range(20, 1450, 50):
        for x in range(20, 700, 60):
            page[y:y + 24, x:x + 40] = rng.random() < 0.6

    def shows(t: float) -> np.ndarray:
        top = int(max(0.0, t - 3.0) * 180)
        return page[top:top + HGT]

    folder, frames = run(leak(5, 0, shows=shows))
    # one double anywhere turns every raster into doubles, which is slow and skips the C steps
    rasters = folder.sum, folder.mean, folder.shown, folder.ring[-1][0], folder.known, folder.calm
    assert [x.dtype for x in rasters] == [np.complex64] * 4 + [np.float32] * 2
    still = match(frames[6], shows(0))
    # a view is some frames old
    moving = max(match(frames[-1], shows(4.99 - k / 60)) for k in range(18))
    assert moving > 0.85 * still


def test_what_moved_can_vanish_without_a_match(monkeypatch):
    page = (np.random.default_rng(5).random((50, 20)) < 0.4).repeat(30, 0).repeat(40, 1).astype(float)
    find, lost = clear.ClearFolder._shift, []

    def shift(self, *a):
        if self.layer is not None and self.followed > 2:
            lost.append(self.beats)
            return (0, 0), 0.0
        return find(self, *a)

    monkeypatch.setattr(clear.ClearFolder, "_shift", shift)
    folder, _ = run(leak(5, 0, shows=lambda t: page[int(max(0.0, t - 3.0) * 180):][:HGT]))
    assert lost and folder.beats > lost[0] + 5


def test_a_run_can_be_ended_from_outside():
    x = leak(5, -5)
    source, keep = Source(x), Keep()
    folder = run_clear(LiveConfig(rate_sps=FS), source, [keep], FREQ, log=lambda m: None,
                       stop=lambda f: f.locked)
    assert folder.locked and len(keep.frames) < 12


def test_tuned_where_no_harmonic_is():
    with pytest.raises(ValueError, match="tune near 280"):
        CarrierFinder(FS, 262e6, 40e6, HT)


def test_blanking_is_found_whatever_the_picture():
    rng = np.random.default_rng(1)
    img = rng.random((VT, 40)) + 1j * rng.random((VT, 40))
    img[HGT:], img[:, 30:] = 0.5 + 0.2j, 0.5 + 0.2j
    assert find_steady_blanking(np.roll(img, (100, 7), (0, 1)), 1 - W / HT, VT - HGT) == (100, 7)


def test_noise_is_hardly_ever_taken_for_a_change() -> None:
    """There are ten looks a second, and each wrong one wipes a patch of a faint picture."""
    folder = clear.ClearFolder(2.5e6, 280.2e6, -2e5, 7, 1056, 628)
    rng = np.random.default_rng(0)
    sure = np.ones((len(folder.tiles), folder.nc), np.float32)
    nothing = np.zeros((folder.vt, folder.nc), np.complex64)
    wrong = 0
    for _ in range(300):
        d = rng.standard_normal((folder.vt, 2 * folder.nc), np.float32).view(np.complex64) / 2 ** 0.5
        found, enough = folder._surprise(d, nothing, sure, sure, sure)
        wrong += bool((found > enough).any())
    assert wrong <= 1
    d[200:240, 20:28] += 1.5                 # a real one is seen
    found, enough = folder._surprise(d, nothing, sure, sure, sure)
    assert (found > enough)[50:60, 20:28].mean() > 0.8


@pytest.mark.skipif(still.compiled is None, reason="installed without a C compiler")
@pytest.mark.parametrize("shape", [(628, 66), (81, 17)])
def test_compiled_steps_match_numpy(monkeypatch, shape):
    rng = np.random.default_rng(3)
    h, w = shape

    def noise(*size):
        return (rng.standard_normal(size) + 1j * rng.standard_normal(size)).astype(np.complex64)

    folder = clear.ClearFolder(2.5e6, 240e6, 0.0, 6, 1056, h, 5.0)
    x, y = noise(h, w), noise(h, w)
    x[h // 3:h // 2, 3:9] += 2
    var = rng.uniform(0.2, 2, (h, w)).astype(np.float32)
    tiles = len(folder.tiles), w
    a, b = rng.uniform(0.1, 1, (2, *tiles)).astype(np.float32)
    folder.loud = rng.uniform(0.5, 2, (tiles[0], 1)).astype(np.float32)
    tones, levels = noise(250, 3), noise(40, 3)
    coarse = noise(40)
    signal = noise(3 * h * w)
    piece = still.Piece(signal, 12345, 77.7, 1e-5)

    def run():
        total = x.copy()
        clear.add(total, y, 0.37)
        left, straight = np.ones((40, 250), np.complex64), np.empty((40, 250), np.complex64)
        still.take_out(left, tones, levels)
        still.turned(left, tones[:, 0].copy(), coarse, straight)
        folder.nc = w
        folder.shown, folder.held = x, [x, y, x, y, x, y]
        mean, loud, middle = folder._halves()
        folder.sum, folder.known = x.copy(), 1 + var
        noise = folder._count(y, 0.7, 2.2)
        counted = folder.sum, folder.known, folder.mean, noise
        folder.mean, folder.known = 0.9 * x, var
        return (clear.clean(x, var), mean, *folder._surprise(x, y, a, b, a), loud, middle, *counted,
                folder.start.raster(piece, 0.6, -2.5), finer(x, 2), finer(x, 4), total,
                left, straight, still.tone_levels(left, tones), np.array(clear.slope(x, var, y)) / 1e4,
                folder._along(np.array([1.3, -0.4])),
                folder._rather(y, x + y, y, 2 * var, 1.7, (-3, 2)) / 100)

    fast = run()
    monkeypatch.setattr(clear, "compiled", None)
    monkeypatch.setattr(still, "compiled", None)
    for i, (f, s) in enumerate(zip(fast, run(), strict=True)):
        if i == 2:                     # chances that are never enough are not worked out in C
            assert ((s > 6) & (s < 40)).any()
            f, s = (np.where(v > 5.5, v, 0) for v in (f, s))
            assert np.mean(np.abs(f - s) > 0.05 * s + 0.1) < 0.01     # nor percentiles interpolated
        else:
            np.testing.assert_allclose(f, s, atol=2e-4)


def test_samples_can_stay_as_the_radio_sent_them() -> None:
    x = leak(1.0, 0, spur=1.5)
    raw = Source(x).data.tobytes()
    size, tone = 2 * 250 * 700, H * 40e6 * (1 - 4e-6) - FREQ + 150
    out = []
    for small in (True, False):
        notch = still.Notch(FS, [5400.0 + H * 40e6 - FREQ])
        rider = Rider(FS, FREQ, tone, H, HT, VT, 1 / 60)
        pieces = []
        for i in range(0, len(raw), size):
            b = raw[i:i + size]
            pieces += rider.push(notch.raw(b) if small else notch.clean(cu8_to_complex(b)))
        out.append(pieces)
    assert len(out[0]) == len(out[1]) > 40
    for a, b in zip(*out, strict=True):
        assert a.at == b.at and abs(a.cycles - b.cycles) < 1e-4
        np.testing.assert_allclose(a.y, b.y, atol=0.02)


def test_ahead_keeps_order_passes_errors_and_stops():
    assert list(ahead(iter(range(20)), lambda: True)) == list(range(20))

    def broken():
        yield 1
        yield 2
        raise OSError("radio gone")

    with pytest.raises(OSError, match="radio gone"):
        list(ahead(broken(), lambda: True))
    before = threading.active_count()
    items = ahead(iter(range(1000)), lambda: True)
    assert [next(items) for _ in range(3)] == [0, 1, 2]
    items.close()
    assert threading.active_count() == before


def test_blanking_is_not_lost_on_a_plain_page():
    def raster(active):
        r = np.full((VT, 66), 0.4 + 0.3j, np.complex64)
        r[:HGT, :50] = active
        rng = np.random.default_rng(1)
        r += 0.02 * (rng.standard_normal(r.shape) + 1j * rng.standard_normal(r.shape))
        return np.roll(r, (100, 7), (0, 1))

    busy = np.random.default_rng(2).random((HGT, 50))
    plain = np.zeros((HGT, 50)) + 1.0
    plain[:60] = busy[:60]             # a large even area under a busy title bar
    finder = still.BlankingFinder((VT, 66), 1 - W / HT, VT - HGT)
    for page in [busy] * 3 + [plain] * 8:
        assert finder.look(raster(page)) == (100, 7)


def test_the_picture_start_does_not_flip_between_two_about_equal_places() -> None:
    """Live at 594 MHz the picture went 4 bins sideways and back every few seconds: part of the
    blanking was no more even than a plain margin beside it."""
    rng = np.random.default_rng(3)
    page = rng.random((HGT, 50)).astype(complex)
    page[:, :4] = 0.4 + 0.3j            # a plain margin as even as the blanking
    finder = still.BlankingFinder((VT, 66), 1 - W / HT, VT - HGT)
    seen = set()
    for i in range(30):
        r = np.full((VT, 66), 0.4 + 0.3j, np.complex64)
        r[:HGT, :50] = page
        # the start of the blanking now and then busy (sound), now and then not
        r[:, 62:] += (0.5 if i % 3 else 0.05) * (rng.random((VT, 4)) - 0.5)
        r += 0.02 * (rng.standard_normal(r.shape) + 1j * rng.standard_normal(r.shape))
        seen.add(finder.look(r))
    assert len(seen) == 1, seen
    moved = np.roll(np.full((VT, 66), 0.4 + 0.3j, np.complex64), 0, 0)
    moved[:HGT, :50] = rng.random((HGT, 50))
    moved = np.roll(moved, (0, 20), (0, 1))  # the raster really moved: the start follows
    for _ in range(10):
        at = finder.look(moved + 0.02 * rng.standard_normal(moved.shape))
    assert at == (0, 20)


def test_following_ends_when_nothing_matches_at_all(monkeypatch):
    folder, _ = run(leak(3, 0))
    folder.layer, folder.speed = (folder.sum, folder.known), np.array([5.0, 0.0])
    folder.held, folder.followed = [folder.mean] * folder.BEAT, 5
    monkeypatch.setattr(folder, "_shift", lambda *a: ((0, 0), 0.0))
    for _ in range(3):
        assert folder._carry(folder.mean, 1.0) is folder.mean
    assert folder.layer is None


@pytest.mark.parametrize("c_code", [True, False])
def test_a_slow_drift_does_not_make_the_picture_jump(c_code, monkeypatch) -> None:
    """One sample per bin, a little off: each frame then sits elsewhere between the bins."""
    if not c_code:
        monkeypatch.setattr(still, "compiled", None)
    elif still.compiled is None:
        pytest.skip("installed without the C code")
    bins, step = 4000, 1 + 3e-5
    x = np.arange(bins * 8) * step
    wave = np.exp(2j * np.pi * 0.2 * x).astype(np.complex64)
    late = []
    for start in range(0, bins * 7, bins):
        out = np.zeros(bins, np.complex64)
        still.fold(wave[start:start + bins], out, x[start] % bins, step)
        there = np.exp(2j * np.pi * 0.2 * (np.arange(bins) + 0.5))
        late.append(np.angle(np.vdot(there[50:-200], out[50:-200])) / (2 * np.pi * 0.2))
    assert np.abs(late).max() < 0.02        # bins; the nearest bin would be off by up to 0.5

def test_a_fade_does_not_hand_over_to_another_devices_tone() -> None:
    """Seen at 240 MHz: ten times stronger, a kilohertz away, and it never came back from there."""
    fs, tone, rng = 2.5e6, -201150.0, np.random.default_rng(3)
    rider = Rider(fs, 240.2e6, tone, 6, 1056, 628, 0.02)
    t, n, off = np.arange(int(3.2 * fs)) / fs, 250_000, []
    ours = 0.03 * np.exp(2j * np.pi * tone * t).astype(np.complex64)
    ours[int(1.0 * fs):int(1.6 * fs)] = 0
    x = ours + (0.3 * np.exp(2j * np.pi * (tone + 1085) * t)).astype(np.complex64)
    x += rng.normal(0, 0.7, (len(t), 2)).astype(np.float32).view(np.complex64)[:, 0]
    for i in range(0, len(x), n):
        off += [p[2] - tone * p[1] / fs for p in rider.push(x[i:i + n])]
        assert abs(rider.tone - tone) < 100
    assert abs(rider.tone - tone) < 2
    assert abs(off[-1] - off[10]) < 24           # turns: a column of the picture at most


@pytest.mark.parametrize("samples", [28, 94, 5000])
def test_a_few_samples_lost_without_a_word_do_not_move_the_picture(samples: int) -> None:
    x, at = leak(6, 0), 4_030_000
    folder, frames = run(np.concatenate([x[:at], x[at + samples:]]))
    assert folder.slips == 1 and folder.seconds > 4
    assert min(match(g) for g in frames[-6:]) > 0.85


def test_a_new_page_or_a_scrolled_one_is_not_a_slip() -> None:
    page = (np.random.default_rng(5).random((50, 20)) < 0.4).repeat(30, 0).repeat(40, 1).astype(float)

    def shows(t: float) -> np.ndarray:
        if t < 4:
            return page[int(max(0.0, t - 3.0) * 180):][:HGT]
        return np.roll(page[700:700 + HGT], 330 if t < 5 else 0, 1)       # the same, further along

    folder, _ = run(leak(6, 0, shows=shows))
    assert folder.slips == 0


def test_a_new_page_after_a_retune_is_taken_after_a_few_beats():
    """Live: a page put up while the radio listened beside the band was dropped beat after beat for
    50 s, as if cut by the retune, and the old page stood still."""
    folder, _ = run(leak(3, 0))
    rng = np.random.default_rng(5)
    other = (rng.standard_normal(folder.shown.shape)
             + 1j * rng.standard_normal(folder.shown.shape)).astype(folder.shown.dtype)
    folder.expect_slip()
    before = folder.beats
    for lock in [True, False] * 15:
        folder.bursts.append(folder.bursts[-1])
        folder._beat(other * float(np.abs(folder.shown).mean()), folder.usual, lock)
    assert folder.beats - before >= 15


def test_averaging_disabled_shows_each_update_alone():
    """Lucas: Average down to Disabled, for a picture as live as a single-frame viewer. Each update
    then holds its own beat only: a change shows at once, and a faint page stays noisy."""
    from rephos.live.sidebar import OFF_S
    keep = Keep()
    late = np.roll(screen(), (90, -60), (0, 1))
    x = leak(6, 10, shows=lambda t: screen() if t < 4.5 else late)
    folder = run_clear(LiveConfig(rate_sps=FS), Source(x), [keep], FREQ, max_s=OFF_S,
                       log=lambda m: None)
    assert folder.max_n < 1
    assert float(folder.known.max()) * folder.usual * folder.beat_s <= 1.01 * folder.beat_s
    assert match(keep.frames[-2], late) > 0.5
    # every frame of the screen once locked, about 60 a second, not one picture each 0.25 s
    one = keep.frames[-1].shape
    assert len(keep.frames) > 45 * 2 and all(f.shape == one for f in keep.frames[-30:])
    assert not folder.frames                         # none left behind


def test_single_frames_are_not_kept_unless_averaging_is_disabled():
    keep = Keep()
    folder = run_clear(LiveConfig(rate_sps=FS), Source(leak(4, 10)), [keep], FREQ,
                       log=lambda m: None)
    assert not folder.keep_frames and not folder.frames
    assert len(keep.frames) < 4 / 0.25 + 2


def test_a_slow_window_skips_single_frames_instead_of_falling_behind():
    """uConsole: drawing all 60 frames a second took a whole core and lost 42 % of the signal. A
    window too slow for them all now gets fewer, spread out, the newest kept."""
    import time

    from rephos.live.sidebar import OFF_S

    class Slow(Keep):
        def show(self, g):
            time.sleep(0.03)
            return super().show(g)

    class Live(Source):
        realtime = True

    keep = Slow()
    run_clear(LiveConfig(rate_sps=FS), Live(leak(5, 10)), [keep], FREQ, max_s=OFF_S,
              log=lambda m: None)
    late = len(keep.frames)
    assert 5 < late < 5 / 0.03 + 10                  # some, but no more than the time allows


def test_single_frames_come_evenly_not_in_bursts(monkeypatch):
    """uConsole: a whole chunk's work came first, then its pictures, so they came in bursts with a
    pause four times a second. Frames are now taken and drawn one at a time."""
    import time

    from rephos.live.sidebar import OFF_S

    class Timed(Keep):
        def __init__(self):
            super().__init__()
            self.at = []

        def show(self, g):
            self.at.append(time.monotonic())
            return super().show(g)

    class Live(Source):
        realtime = True

    beat = clear.ClearFolder._beat

    def slow(self, *a, **k):                           # a beat's work as long as on a uConsole
        time.sleep(0.04)
        return beat(self, *a, **k)

    monkeypatch.setattr(clear.ClearFolder, "_beat", slow)
    keep = Timed()
    run_clear(LiveConfig(rate_sps=FS), Live(leak(5, 10)), [keep], FREQ, max_s=OFF_S,
              log=lambda m: None)
    gaps = np.diff(keep.at[len(keep.at) // 2:])         # once it runs steadily
    assert len(gaps) > 20
    # bursty: 0.155 s here, 0.23 s on a uConsole, about ten times in these seconds. One or two can be
    # the computer being busy with something else
    assert np.sort(gaps)[-3] < 0.13, np.sort(gaps)[-5:]
    assert keep.at[-1] - keep.at[0] < 5                 # and never waits so long it falls behind


def test_the_radios_own_clock_beside_the_screens_tone_is_taken_out_and_stays_put():
    """HackRF at 320 MHz, 800x600: 17 dB over the screen's tone and 14 frame steps beside it."""
    fs, r = 2.5e6, np.random.default_rng(2)
    n = np.arange(int(fs))
    screen, own, near = -200e3, -200e3 + 834.0, -200e3 + 50.0
    x = np.exp(2j * np.pi * screen / fs * n) + 7 * np.exp(2j * np.pi * own / fs * n)
    x = (x + r.normal(size=n.size) + 1j * r.normal(size=n.size)).astype(np.complex64)
    notch = still.Notch(fs, [own + 3.0], [own, near], screen)
    assert notch.tones == [own] and notch.wander == 0
    y = np.concatenate([notch.clean(p) for p in np.split(x, 4)])
    assert notch.tones == [own]

    def level(z, f):
        return abs((z * np.exp(-2j * np.pi * f / fs * n)).mean())

    assert level(y, own) < 0.1 and level(y, screen) > 0.95


def test_a_hackrf_knows_where_it_hears_itself():
    from rephos.live.radio import HackRfRadio, Radio
    r = SimpleNamespace(clock_hz=HackRfRadio.clock_hz, rate_sps=16e6)
    assert Radio.own_tones(r, 321.28e6) == [-1.28e6]
    assert Radio.own_tones(r, 297e6) == [-7e6, 3e6]
    assert Radio.own_tones(SimpleNamespace(clock_hz=0.0, rate_sps=2.5e6), 320e6) == []
