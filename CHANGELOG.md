# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- HackRF through its own library: it changes frequency without starting again, so a search is quicker and
  slice joining works. It listens as wide as the computer can follow (up to 16 MS/s), starts in the Phase
  view, and its quietest stage is turned up first. Nothing changes for the RTL-SDR.
- The stats bar says whether the picture is live: a red dot with **Live** and how many seconds the picture
  is behind, **Waiting** while nothing new comes, and **Hung** when the window itself is stuck.
- Ctrl+Q closes rephos.

### Changed

- A fast radio locks on to the strongest 2.5 MHz of what it hears, so it finds faint pages that were lost
  in the noise of its whole band. The picture still uses all of it.
- With fast radios the values between two samples are always calculated, which shows thin strokes that
  used to fall between them.
- A HackRF goes to a lower sample rate by itself when the computer keeps missing signal, unless `--rate`
  says which one to use.
- Slice joining asks less of the outer slices of a fast radio, where noise alone is easier to tell apart.
- Esc no longer closes rephos. It closes an open info window or leaves a field, and pressing it once more
  does no harm.

### Fixed

- With `--freq`, a radio that stops sending for a moment no longer closes the window: it says so, starts
  the radio again and carries on. A HackRF gets a few seconds before it counts as stopped.
- When the window closes by itself, the terminal says why.
- A HackRF that stops for a moment is started again at once, and the picture keeps its average.
- A HackRF whose own small buffer runs over, which tears the picture and was never told, now goes to a
  lower sample rate, also when `--rate` asked for more.
- A HackRF Pro could come out of a rest with a tuner that never settled, which smears every line until no
  picture is left. It is now started on a frequency where that is rare, and tuned again
  until it is steady.
- A screen is found much sooner with a HackRF: how clear its picture is was judged far too low at high
  sample rates, so the search went on for a minute.
- The page no longer sits sideways, cut in two, when it has a plain column about as wide as the blanking,
  as mail and chat programs do. An unsure first place is given up once a surer one is found.
- A phone mast is no longer taken for a picture, which a wide radio did now and then: what a narrow
  transmitter beside the screen's tone sends is left out when a band is judged. A band that turns out to
  hold no picture after all is left again.
- Bars no longer cover the page when the HackRF hears its own clock right beside the screen's tone, as at
  800x600 and other modes with a round pixel clock. Its own tones are taken out from the start.
- When a radio loses samples while the picture is weak, the picture no longer shows everything twice or
  starts over.
- With a HackRF the picture is much cleaner: lines of text and plain areas are taken out of the noise over
  the same width as with an RTL-SDR, and the finer detail is added on top. It used to be grainier than an
  RTL-SDR on the same signal.
- With a HackRF a changed or moving page shows up about as soon as with an RTL-SDR.
- Slice joining no longer starts by itself with a HackRF, which froze the picture for 8 s again and again.
  Join now still does it.
- When two bands look equally good, both are listened to for longer before one is shown.
- Among bands that are all faint, a wide radio listens to six for longer, not to three.
- A band on which the picture keeps jumping is left after some 20 seconds, and comes last in the next choice.
- After a change to another page the one before no longer shines through for a minute with a wide radio:
  changes too faint to see in one spot are found over larger parts of the picture.
- A black page no longer starts a new search after a few seconds.
- A page that was first placed slightly off moves to its right place after a few looks.
- A few losses in the HackRF's own buffer no longer make it start over at a lower rate.
- Slice joining can listen to up to four slices on each side of the band (Advanced settings), for finer
  detail. Slices in which the screen can't be heard are left out.
- Slice joining fits the slices together exactly, also those of a fast radio. They were up to a few
  samples out of step, which blurred the finest detail or left it out.
- Joined slices keep more of the faint detail that tells letters apart.
- With `--freq`, a start on noise no longer lasts: without a picture after 20 seconds it looks for the
  screen's tone again.
- A faint screen is locked onto sooner, and its page no longer jumps about until then.

## [0.1.2] - 2027-01-02

### Fixed

- The window no longer freezes when the terminal that `rephos` was started from stops showing its output,
  for example while the screen is locked.

## [0.1.1] - 2027-01-01

### Added

- Slice joining: on a still page the radio also listens just below and above the band, and the slices are
  joined into a picture with finer detail across each line. It starts with **Join now** on the new Post
  tab, which shows its progress or what it waits for. Noisy passes are averaged together before they are
  joined.
- Post tab with switches for slice joining, motion following and FoldNet. Each name shows its pros and
  cons, and each switch asks before it turns on something costly. **Advanced settings** holds the finer
  settings of slice joining: by hand or automatic, listening time, passes, waits and slice spacing. All
  of them are remembered.
- Average goes down to Disabled: every frame the screen sends is shown on its own, up to 60 a second.
  Only a strong signal is readable that way.
- Thin stats bar on top of the window: CPU, memory and GPU of the computer, and an estimate of how free
  of noise the picture is. A button on the Live tab or the `s` key turns it on and off.
- FoldNet can clean the live picture, with NumPy alone. Off at first, and it needs a model file, which is
  not included.
- FoldNet can be trained on real recordings of known screens.
- Animated start pages.

### Changed

- The window shows every new picture as soon as it is there: about ten a second instead of four.
  `--every` sets a fixed pace instead.
- Listening, averaging, drawing and the window each run on their own, so a click is answered while the
  rest is busy.
- A readable screen opens at once, also when its page is dark.
- A monitor that changes its mode is followed in about a third of the time.
- Less computing and memory for the same averaging.

### Fixed

- The picture is put back in place when the radio loses a few samples, instead of jumping sideways.
- The picture's place comes from the timing of the video mode, so its left edge is no longer cut off when
  another tone of the page is as strong as the right one.
- A band switch that fails goes back to the last good band instead of closing the window.
- A lost picture is looked for again by itself, for example after the antenna has moved.
- The window says so within about a second when the radio is pulled out.
- Averaging goes on through short bursts of interference on a still page.
- Strong tones of other devices that fall on the picture's own steps are taken out, and parts of the
  picture are no longer mistaken for such tones.
- Ctrl+C ends the program while the start pages are shown.

### Known problems

- Small text is not readable with an RTL-SDR.
- At long range the search can settle on another device.
- When the terminal that `rephos` was started from stops showing its output, the window can freeze.
- After a page change, joined detail of the old page can stay for about three seconds.
- HackRF and SoapySDR radios are supported in code, but the live view has not been proven on either.
  Better HackRF support is planned for 0.2.0.
- Brightness, Contrast, Sharpen, Less noise, Real colors and the Manual tab are laid out but do nothing yet.

## [0.1.0] - 2026-12-24

First release.

### Live view

- `rephos` finds a screen, its video mode and its clearest frequency without any settings, and shows the
  picture. It knows about 180 modes.
- Averages the waves in step with the monitor's clock, so pictures weaker than the noise become readable.
- Every area of the picture has its own averaging time, and moving content is followed.
- Takes out steady tones from other devices.
- Picks frequency and gain again when the signal fades.
- Window with a radio graph, clarity bars for every frequency, and controls for band, gain and averaging.
- Phase view, heat colors and inverted colors.
- Calculates the values between two samples, so the picture has no blocks.
- Averages faint pictures for up to two minutes.
- Says so when the radio is unplugged or the page is empty, and follows a monitor that changes its mode.
- RTL-SDR support. HackRF and SoapySDR radios are supported in code but not tested on the device.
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

[Unreleased]: https://github.com/Shlucus/Re-Phosphor/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/Shlucus/Re-Phosphor/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/Shlucus/Re-Phosphor/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Shlucus/Re-Phosphor/releases/tag/v0.1.0
