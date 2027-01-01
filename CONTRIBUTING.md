# Contributing

Thanks for looking in. There are two good ways to help: test it on hardware we don't have, or change
the code.

## Report a test

Results from other monitors, cables and radios are worth more than anything else right now, and so are
the ones where nothing was found. Use the
[test report form](https://github.com/Shlucus/Re-Phosphor/issues/new?template=test_report.yml).

Only test equipment you own or have written permission to test. Put a test page on the screen before you
share a picture or a recording: a leak recording contains whatever the screen showed, private messages
included.

## Change the code

```bash
git clone https://github.com/Shlucus/Re-Phosphor && cd Re-Phosphor
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
ruff check src tests
pytest
```

The tests need no radio. Those for the live window need `python3-tk` and a display, and are skipped
without one; `xvfb-run pytest` gives them a virtual display. Tests for the restore stage are skipped
without PyTorch.

For a larger change, please open an issue first so we can agree on the direction. For a pull request:

- One topic per pull request, with a test for what it changes.
- A title of at most 72 characters that says what changes for the user.
- For anything that affects speed or picture quality, numbers from before and after, and whether they
  come from a real recording or a simulation. Simulations have been too kind before.
- Your contribution is under the same license as the project, GPL-3.0-or-later.
- No recordings, checkpoints or screenshots of other companies' software in the repository.

The code has to keep up on a Raspberry Pi CM4. Prefer running updates over solving a whole window again,
and avoid Python loops over pixels.

## Where things are

| | |
|---|---|
| `src/rephos/live/scan.py` | finds screens and judges frequencies |
| `src/rephos/live/still.py`, `clear.py` | follow the clock, average each area for as long as it holds |
| `src/rephos/live/_clear.c` | the slow steps of that in C, with a Python version of each |
| `src/rephos/live/auto.py`, `sidebar.py`, `start.py` | the live window |
| `src/rephos/live/radio.py` | radios, and what each kind starts with |
| `src/rephos/live/_ring.c` | where a HackRF leaves its samples; that radio needs it |
| `src/rephos/raster/`, `stack/`, `restore/` | the offline pipeline |
| `src/rephos/colorize/` | how colors leak, and the color map |
| `configs/` | settings for the offline pipeline |

After changing a `.c` file, run `pip install -e .` again.

## Open problems

- **HackRF and SoapySDR radios** have never been run on the device.
- **Two real screens at once.** Works in simulation, never tried for real. Two outputs that share one
  clock can't be told apart at all.
- **Wrong screen at long range.** When the wanted screen is very faint, the search sometimes settles on
  another device.
- **Unknown video modes.** The search only knows modes from a table.
- **Picture controls.** Brightness, Contrast, Sharpen and Less noise are laid out in the window but not
  connected.
- **Small text.** With enough bandwidth it should be possible. Recordings from a radio with 20 MHz or more
  would help a lot.
