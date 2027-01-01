# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

Everything below will be the first release, 0.1.0.

### Live view

- `rephos` finds a screen, its video mode and its clearest frequency without any settings, and shows the
  picture. It knows about 180 modes.
- Averages the waves in step with the monitor's clock, so pictures weaker than the noise become readable.
- Every area of the picture has its own averaging time, and moving content is followed.
- Takes out steady tones from other devices.
- Picks frequency and gain again when the signal fades.
- Window with a radio graph, clarity bars for every frequency, and controls for band, gain and averaging.
- Phase view, heat colors and inverted colors.
- Post tab with switches for slice joining, motion following and FoldNet. Each name shows its pros and
  cons, and each switch asks before it turns on something costly.
- Slice joining: on a still page the radio also listens just below and above the band, and the slices are
  joined into a picture with finer detail across each line.
- Join now and Advanced settings on the Post tab: joining starts by hand (or Automatic), with its
  listening time, passes, waits and slice spacing set there and remembered.
- After a joining pass, samples the radio lost while retuning are put right instead of being taken
  for a new page, and a page change has to last half a second to end the joined picture.
- Slice joining skips noisy passes, removes a stray tone, keeps only steady detail from the side
  slices, and shows its progress on the Join now button.
- Join now treats a page as still when under 1 % of it changes, so one noisy spot no longer stops it,
  and joined detail is placed where it fits the live picture best (or left out if it fits nowhere).
- Joining ends only when the page looks different from when it began, checked a few seconds after a
  change is seen, and the picture no longer jumps sideways between two about equal starting places.
- Slice spacing now goes up to 70 % and starts at 60 %, which gave the finest detail on real pages.
- A somewhat noisy joining pass counts for less instead of being skipped; only really bad ones are
  skipped, so a weaker signal still gets joined.
- Joining passes on one page are averaged together before they are joined, so several noisy passes
  make one clean picture instead of each being judged alone "Average passes" in Advanced settings turns
  this off.
- Average goes down to Disabled: every update of the picture is shown on its own, with no averaging,
  for a fully live picture when the signal is strong enough.
- With Average on Disabled, every frame the screen sends is shown on its own, up to 60 a second.
- Thin stats bar on top of the window: CPU, memory and GPU of the computer, and an estimate of how free
  of noise the picture is. A button on the Live tab or the `s` key turns it on and off.
- Less work for the same picture: fewer passes over the averages, a cheaper window, and slices joined
  in less time and memory.
- The window shows every new picture as soon as it is there: ten a second instead of four, and also with
  slice joining, which brought it down to one a second. `--every` sets a fixed pace instead.
- Listening, averaging, drawing and the window each run on their own, so a click is answered while the
  rest is busy.
- Slice joining no longer loses passes that were asked for just before the radio began the one before.
- FoldNet in the live view runs with NumPy alone: it cleans the averaged picture every few seconds,
  before it is drawn. Off at first; needs a model file.
- Calculates the values between two samples, so the picture has no blocks.
- Averages faint pictures for up to two minutes.
- Says so when the radio is unplugged or the page is empty, and follows a monitor that changes its mode.
- RTL-SDR support. HackRF and SoapySDR radios are supported in code but not tested on the device.
- HackRF through its own library: it changes frequency without starting again, so a search is quicker and
  slice joining works. It listens as wide as the computer can follow (up to 16 MS/s), starts in the Phase
  view, and its quietest stage is turned up first. Nothing changes for the RTL-SDR.
- With fast radios the values between two samples are always calculated, which shows thin strokes that
  used to fall between them.
- `rephos scan` lists the screens in reach. Recordings can be replayed in place of a radio.
- `install.sh` for Linux, with a menu icon.

### Offline pipeline

- Capture, raster, stack and restore stages with cached results and SHA-256 hashes of every file.
- `raster.method: live` turns a real recording into one clear picture with the lock of the live view.
- Restoring with the pretrained Deep-TEMPEST network.
- Simulation of what an HDMI cable leaks, for tests and training.

### Experimental

- Color map from two or more frequencies.
- FoldNet, a small network for the live average, with its trainer. No trained model is included.

### Known problems

- Small text is not readable with an RTL-SDR.
- At long range the search can settle on another device.
- Brightness, Contrast, Sharpen, Less noise, Real colors and the Manual tab are laid out but do nothing yet.
