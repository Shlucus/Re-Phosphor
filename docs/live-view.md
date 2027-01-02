# Live view

## Install

On Linux:

```bash
git clone https://github.com/Shlucus/Re-Phosphor && cd Re-Phosphor && ./install.sh
```

Afterwards `rephos` opens the live window from any folder, and so does the Re-Phosphor icon in the
menu. Nothing needs root. To update, run `git pull` and `./install.sh` again. `./install.sh --remove`
takes everything away.

On Windows and macOS: `pipx install git+https://github.com/Shlucus/Re-Phosphor`.

Two small C files make averaging faster. They are built during the install when a C compiler is
present. Without one the same steps run in Python, which is slower.

## Start

```bash
rephos                         # find a screen, show it and follow it
rephos live --full-search      # list every screen in reach first, then pick one
rephos scan --pictures found/  # only list them, with a small picture of each
```

The window asks which radio to use and remembers the answer (`--radio` skips the question). It then
shows what the search is doing, and changes to the picture as soon as there is one.

The first clear picture opens at once. When all are faint, they are compared first. **More screens**
goes on with the search, and pressed again it looks more thoroughly. If the antenna moves and the
signal fades, frequency and gain are picked again for the same screen.

## The strip beside the picture

On top is the band the radio is tuned to, live, with the tone the picture is locked on in green. Below
is every multiple of the screen's pixel clock:

- The filled bar is how clear the picture was when that frequency was last measured.
- The thin outline is how strong the signal is. A strong signal does not have to carry a picture.
- A dot has not been measured yet.
- A dark bar was measured before the signal changed.

Click a bar to go there. A radio hears one of them at a time, so the picture pauses while others are
measured.

## Controls

**Live** is for the radio:

| Control | Keys | |
|---|---|---|
| Screen | | step through the screens that were found, or type a number and Enter in the terminal |
| Band | Up, Down | next multiple of the pixel clock |
| Gain | `+`, `-` | of the radio |
| Average | `[`, `]` | longest averaging: longer is cleaner, shorter follows faint changes sooner; Disabled (below 1 s) shows every frame the screen sends on its own, up to 60 a second, as live as it gets, but only a strong signal reads that way |
| Automatic | `a` | back to picking band and gain by itself, after you set one by hand |
| Measure all | | listen at every multiple once, which takes some seconds |
| More screens / Find screens | | go on with the search for other screens / start a new one |
| Save picture | | a `.png` in the current folder |
| Stats bar | `s` | the thin bar on top, on or off (see below) |

**Picture** is for how the picture is shown. It does not touch the reception:

| Control | Keys | |
|---|---|---|
| Strength / Phase | `p` | Strength shows how strong the signal is at every spot. Phase uses the timing of its waves too: the background is dark, and other colors stand out from it, even equally strong ones |
| Heat / Gray | `h` | dark is purple, bright is orange and yellow |
| Invert | `i` | dark becomes bright: light text on a dark page is often easier to make out |

Real colors, Brightness, Contrast, Sharpen and Less noise are laid out but do nothing yet. The same
goes for Apply on the **Manual** tab.

**Post** (post-processing) has a switch for each kind of processing that costs time or computer power.
Click an underlined name to read its pros and cons. Turning one on asks first and says what it costs.
The choice is remembered for the next start.

| Switch | Starts | |
|---|---|---|
| Slice joining | on (by hand) | after **Join now**, while the page stands still, the radio listens just below and above the band for 3 s each, up to 4 times 15 s apart, and adds what only those slices heard to the live picture: finer detail across each line, while the live picture's long average keeps the rest clean. The picture stops for about 8 s each time. Needs a radio that can change frequency without stopping its stream: RTL-SDR (rtl_tcp), HackRF or SoapySDR. Measured with an RTL-SDR at 1.5 ft on an 800x600 page: the headline matched the page 0.78 instead of 0.64 |
| Motion following | on | scrolling and changed parts of the screen show up at once instead of smearing. Off: one long average everywhere, which costs less |
| FoldNet | off | a trained network takes noise out of the averaged picture every few seconds, before it is drawn. Helps most on weak pictures; on very weak ones it can get letters wrong. Runs with NumPy alone (no PyTorch). Needs a model file at `~/.local/share/rephos/foldnet.npz` (or named in `REPHOS_FOLDNET`) |

Slice joining starts by hand: press **Join now** on the Post tab, and it joins as soon as the screen is still. **Advanced settings** (next to it) holds the finer settings, changed as you tap and remembered: Mode (Manual, or Automatic to start by itself whenever the screen stays still), Listening time, Passes, Time between passes (Automatic only, greyed out in Manual), Average passes (On: the passes are averaged together before joining, so noisy ones add up to a clean picture), Wait for still screen, Slices on each side (1 to 4: more give finer detail as long as the screen can be heard there, and take longer), and Slice spacing (starts at 60 %, up to 70 %). Tap a name there for details; **Default** puts them all back. While it works, the button shows what it is doing (Waiting..., Joining 2 of 4, then Join more for further passes). A pass that is still too noisy after averaging is kept for the next one and the picture stays as it was (with Average passes off, it is skipped); keep the computer's graphics card idle while joining for the clearest result.

Tab hides the strip, and `--no-sidebar` leaves it out. Esc closes an info window or leaves a field. Ctrl+Q
or the X of the window closes rephos.

## The stats bar

The thin bar on top begins with a dot that says whether the picture is live:

| | |
|---|---|
| Live, 0.1 s behind | new signal keeps coming, and this is how long after the radio heard it you see it |
| Waiting 4 s | nothing new for that long: the radio is silent, measures other bands, or listens beside the band for slice joining. The picture is an old one |
| Recording | the picture comes from a file |
| Hung 3 s | white on red: the window itself is stuck and doesn't answer |

The seconds behind leave out what every picture needs at least, such as the radio's own buffer. A long
average still holds older signal too: see **averaging** at the bottom of the strip. "Hung" works on
Windows and on Linux, not on macOS.

Then, once a second:

| | |
|---|---|
| CPU | how busy the processor is, all cores and all programs together |
| Memory | in use on the whole computer |
| GPU | how busy the graphics are, all programs together. Raspberry Pi, AMD (Linux) and NVIDIA. Others show "not available" |
| Detail | how free of noise the picture is: near 1 almost no noise is left, near 0 it is mostly noise |

Detail is an estimate, which is why it has a "~". It can't see blur, and it doesn't say how close the
picture is to the real screen: that would need the real screen to compare with. Slice joining and
FoldNet don't change it. "-" means no picture is certain yet.

<img src="images/live-window-phase.png" width="783" alt="The live window with the phase view on: bright letters on a black page">

*Phase view. A recording from about 2 ft away, replayed.*

<img src="images/live-window-heat.png" width="783" alt="The live window with heat colors on">

*The same recording in heat colors.*

## Radios

| Radio | `--radio` | Needs | Tested |
|---|---|---|---|
| RTL-SDR | `rtl`, or `rtl:1` for the second one | `rtl_tcp` (package `rtl-sdr`) | yes |
| RTL-SDR on another machine | `rtl_tcp://HOST:PORT` | a tunnel: `rtl_tcp` has no password | no |
| HackRF | `hackrf` | `libhackrf` (package `hackrf`) | not on the device yet |
| Airspy, SDRplay, LimeSDR, USRP and others | `soapy:driver=...` | SoapySDR's Python module | not yet |

## Useful options

| Option | |
|---|---|
| `--mode 1920x1080@60` | look for one mode only, which is faster |
| `--low`, `--high` | limits of the search, in Hz |
| `--freq 320.2e6 --mode 800x600@60` | no search: stay on this frequency |
| `--file rec.cu8 --freq ... --mode ...` | replay an `rtl_sdr` recording |
| `--max-memory 60` | longest average in seconds |
| `--every 0.5` | seconds between two pictures. Without it the window shows every new one, about ten a second, or every frame of the screen with Average on Disabled |
| `--mp4 out.mp4` | save the view as a video (needs `ffmpeg`) |

With `--freq` only the band in use is measured, and with a recording only the averaging can be changed.
`rephos live --help` lists everything.

## Nothing shows up?

1. Put the antenna right beside the HDMI cable, near the plug.
2. Show large, high-contrast text. A plain page leaks no detail, and thin lines are too fine for an
   RTL-SDR.
3. Close video streaming apps. They can blank the leaked picture.
4. Set the monitor to 800x600 or 1280x720 at 60 Hz. Fewer pixels means more detail per sample.
5. Move other electronics away: chargers, 3D printers and USB hubs can be louder than the leak.

A well-shielded cable may simply not leak enough. That is good news for its owner, and still worth
[reporting](https://github.com/Shlucus/Re-Phosphor/issues/new/choose).
