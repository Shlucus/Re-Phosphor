<h1 align="center">Re-Phosphor</h1>

<p align="center"><b>See what your HDMI cable gives away, with a cheap USB radio.</b></p>

<p align="center">
  <a href="https://github.com/Shlucus/Re-Phosphor/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/Shlucus/Re-Phosphor/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue"></a>
  <img alt="Python 3.10 or newer" src="https://img.shields.io/badge/python-3.10%2B-blue">
</p>

<p align="center">
  <img src="docs/images/demo.gif" width="864" alt="Three pictures side by side. Left: a test page reading HELLO LUCAS 800x600. Middle: the same words received from 2 ft away, sharp within two seconds. Right: received from 12 ft away, coming out of the noise over half a minute.">
</p>

Every HDMI cable leaks a faint radio copy of the picture it carries. Re-Phosphor finds that signal,
works out which kind of screen it comes from, and rebuilds the picture while you watch.

Above are two real recordings of the same test page, made with an RTL-SDR and replayed at four times
the speed. The time counts from the start of averaging, once the signal is found. The gray levels are
stretched, because the page itself is dark. [How these pictures were made](docs/how-it-works.md#the-pictures-in-the-readme)

Re-Phosphor is for security researchers, radio amateurs and anyone who wants to know how much their own setup
leaks. The effect has been known since Wim van Eck's paper of 1985, and the wider field is called
TEMPEST.

> [!IMPORTANT]
> Only capture screens you own, or have written permission to test. Reading anyone else's screen is
> interception, and illegal in most countries (for example Criminal Code s. 184 in Canada and
> 18 U.S.C. § 2511 in the US).

## Try it

On Linux, with an RTL-SDR:

```bash
sudo apt install rtl-sdr python3-tk python3-venv
git clone https://github.com/Shlucus/Re-Phosphor && cd Re-Phosphor && ./install.sh
rephos
```

`rephos` asks which radio to use, looks for a screen and shows it. You don't enter a resolution, a
refresh rate or a frequency. Start with the antenna right beside the HDMI cable and large text on
the screen, then move away. On Windows and macOS, install with
`pipx install git+https://github.com/Shlucus/Re-Phosphor`.

No radio? Simulate a leak and rebuild the picture from it:

```bash
pip install -e .
rephos simulate -c configs/demo_restore.yaml
rephos run -c configs/demo_restore.yaml --set 'run.stages=[capture,raster,stack]'
# page:   data/samples/demo_1600x900.gt.png
# result: runs/demo_restore/02_stack/stacked.png
```

## What it can read today

Measured on real hardware: an RTL-SDR in a uConsole (Raspberry Pi CM4), one desktop monitor, one HDMI
cable, a test page with large letters.

| Antenna to cable | Screen modes | Result |
|---|---|---|
| 60 cm (2 ft) | 800x600, 1280x720, 1920x1080 | Large text readable, first picture after about 10 s |
| 1 m | 800x600, 1280x720, 1920x1080 | Large text readable |
| About 3.7 m (12 ft) | 800x600 | Large text readable after about 30 s of averaging, first picture after about 90 s |

<img src="docs/images/live-12ft.png" width="600" alt="The words HELLO LUCAS 800x600, slightly rough at the edges and easy to read">

*About 12 ft away after 60 s of averaging, at 280.2 MHz. Replayed from a recording.*

Small text is out of reach with this radio. An RTL-SDR hears about 2.5 MHz of a signal that is
hundreds of MHz wide, so one sample covers 16 pixels at 800x600 and about 60 at 1080p. A radio with
more bandwidth sees finer detail; see [choosing a radio](docs/hardware.md). Other monitors and cables
can leak far more or far less than ours, and [reports from other setups](CONTRIBUTING.md) are very
welcome.

## What is different here

Good tools came first. [TempestSDR](https://github.com/martinmarinov/TempestSDR) made this a live
hobby, [gr-tempest](https://github.com/git-artes/gr-tempest) brought it to GNU Radio, and
[Deep-TEMPEST](https://github.com/emidan19/deep-tempest) showed that a neural network can read text
from a 50 MHz recording. Re-Phosphor aims at the other end: the cheapest radio, a small computer, and
nothing to tune by hand.

- **It finds the screen by itself.** The search knows about 180 video modes and tells screens of the
  same mode apart by the few parts per million their clocks differ.
- **It picks the frequency by picture, not by signal strength.** The strongest frequency often carries
  no picture at all. Re-Phosphor splits what it heard into two halves and measures how much detail both
  agree on.
- **It adds up waves instead of loudness.** The leak runs on the monitor's own clock. Following that
  clock lets the picture add up while noise cancels, which is what makes a signal below the noise
  readable.
- **Every part of the picture has its own averaging time.** A still area keeps getting cleaner. An area
  that changes starts over at once, and scrolled content takes its average along.
- **It uses the phase, not only the strength.** Two colors can leak equally strongly and still differ in
  the timing of their waves. The phase view shows how far each spot is from the background in both.
- **It removes other devices.** Steady tones from power supplies and other electronics are taken out
  before averaging.
- **It estimates color from more than one frequency.** This part is experimental. It needs a test card
  first, and it finds colored areas such as buttons, not colored text.

[How it works](docs/how-it-works.md) explains each step without assuming radio knowledge.

## The live window

<img src="docs/images/live-window.png" width="783" alt="The live window: the picture on the left, a radio graph and controls on the right">

*A recording from about 2 ft away, replayed. Only two frequencies were recorded, so only two have a bar.*

The strip on the right shows what the radio hears. Each bar is one frequency where this screen leaks:
the filled part is how clear the picture is there, the outline is how strong the signal is. Click a
bar to go there. The [guide to the live view](docs/live-view.md) covers all controls, radios and
options.

## Limits worth knowing

- **Scrambled links can't be shown.** That covers modes above 340 MHz, such as 4K at 60 Hz, and
  DisplayPort.
- **Streaming apps can blank the leak.** With a video streaming app open on the same computer, our test
  monitor could still be found but its picture was empty. Copy protection (HDCP) is the likely cause.
- **Two outputs on one clock look like one screen.** That can happen when one graphics card drives both.
- **Only the RTL-SDR has been tested on real hardware.** HackRF and SoapySDR support is written, and
  waiting for someone to try it.

## Protect your own screen

A better shielded, shorter cable, ferrites at both ends and more distance all help.
[Reducing leakage](docs/reducing-leakage.md) lists what to try. Measure again after each change.

## Documentation

| | |
|---|---|
| [Live view](docs/live-view.md) | Installing, controls, radios, options |
| [How it works](docs/how-it-works.md) | From radio waves to a picture, step by step |
| [Choosing a radio](docs/hardware.md) | What bandwidth buys you, antennas, placement |
| [Recordings and restoring](docs/pipeline.md) | Offline processing, simulation, neural networks, color |
| [Reducing leakage](docs/reducing-leakage.md) | How to make your setup leak less |
| [Changelog](CHANGELOG.md) | What changed in each version |

## Help out

The most useful thing you can send is a test on a monitor, cable or radio we don't have, including the
ones where nothing was found. [CONTRIBUTING.md](CONTRIBUTING.md) says how, and has a list of open
problems if you'd rather write code.

## Credits

The offline raster stage is a NumPy port of the signal chain in gr-tempest and Deep-TEMPEST
(Fernández, Martínez, Varela, Musé and Larroca, LADC '24,
[paper](https://arxiv.org/abs/2407.09717)). The DRUNet layout follows
[KAIR](https://github.com/cszn/KAIR) by Kai Zhang (MIT). Pretrained weights and datasets are not
included and stay under their authors' terms. [Prior work](docs/how-it-works.md#prior-work) lists the
papers this project learned from.

## License

[GPL-3.0-or-later](LICENSE), like gr-tempest and Deep-TEMPEST. You may use, change and share this program.
If you share a changed version, share its source under the same license.
