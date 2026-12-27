# How it works

```mermaid
flowchart LR
  A[Radio] --> B[Find the screen]
  B --> C[Pick the clearest<br>frequency]
  C --> D[Follow the<br>monitor's clock]
  D --> E[Remove other<br>devices' tones]
  E --> F[Average, each area<br>for as long as it holds]
  F --> G[Live picture]
  C -. signal fades .-> C
```

## Why a cable leaks a picture

HDMI sends every pixel as three 10-bit words, over three pairs of wires, one word per tick of the
**pixel clock**. Each switch between 0 and 1 radiates a little. The amount depends on the bits, so it
depends on the color of the pixel. The leak repeats around every multiple of the pixel clock. For
800x600 at 60 Hz, with its 40 MHz clock, that is 120, 160, 200, 240 MHz and so on.

A radio tuned to one of those multiples hears the picture as a wobble in signal strength and phase,
line after line. If you cut that signal into pieces exactly one line long and stack them, a picture
appears.

## 1. Find the screen

The picture is far too weak to look for directly. But every multiple of the pixel clock also carries a
steady tone, the average of the picture, with copies spaced one line rate apart. A third of a second is
enough to hear those.

The finder adds up the spectrum at the places where the tone and its copies would be, for each of about
180 known video modes and for clocks up to 100 ppm off. No two crystals run at quite the same speed, so
that offset also tells two screens of the same mode apart, and recognizes a screen again after the
antenna has moved.

## 2. Pick the clearest frequency

A strong tone does not mean a visible picture. At every fifth multiple hardly more than the frame around
the picture leaks. So each frequency is judged by its picture: half a second is folded into an image
twice, once from each half of the recording. Detail that appears in both halves is real, because noise
doesn't repeat.

## 3. Add up waves, not strength

Averaging the strength of a signal weaker than the noise mostly collects noise. Re-Phosphor averages
the wave itself. For that every sample has to be turned to the right phase first, and the steady tone
from step 1 gives that phase, frame by frame. It also gives the monitor's clock very precisely, so lines
stay on top of each other for minutes.

Before averaging, steady tones that belong to other devices are taken out. One such tone can hold more
power than all the noise together.

## 4. Let every area have its own averaging time

Long averages are clean but smear anything that moves. So every spot of the picture has its own:

- While a spot stays the same, its average goes on, up to a limit you can set.
- When its last moments differ from its average by more than noise can explain, it starts again from the
  moment it changed.
- When content scrolls or a window is dragged, a second layer of averages moves along with it.
- A spot with little averaging behind it is drawn coarser instead of noisier.

All of this is a running update, so it keeps up on a Raspberry Pi CM4.

## 5. Draw what lies between the samples

At 800x600 an RTL-SDR takes one sample every 16 pixels. Drawn as they are, the samples make wide blocks.
But the averaged wave has a limited bandwidth, so its values between two samples can be calculated. This
has to happen before the wave is turned into a strength, because that step loses the phase the
calculation needs.

By default the picture shows the strength of the wave at every spot. Two colors can be equally strong and
still differ in phase, and then text disappears into its page. The phase view finds the most common value
on the screen, takes it as the background, and shows how far every spot is from it.

## 6. Keep the window smooth

The live view is a chain of four stages, each in a file of its own in `src/rephos/live/`, and each only
knows what the one before it hands over:

| Stage | File | Hands over |
|---|---|---|
| Listen: decode, take out other tones, follow the clock | `hear.py` | short stretches of samples that stand still |
| Average | `clear.py` | a new average every six frames of the screen, ten a second at 60 Hz |
| Draw: find the page, fill in between samples, colors | `draw.py` | a finished picture |
| Show | `show.py` | |

They run side by side on several cores (`lanes.py`), and `run.py` connects them. The window has its own
thread and never waits for the others. If drawing is too slow for every picture, the ones that a newer
one has overtaken are left out, so the view never falls behind the screen.

While slice joining listens beside the band, the picture has to stand still: one radio can only listen in
one place.

## The pictures in the README

They come from real recordings of one monitor at 800x600, made with an RTL-SDR about 2 ft from the cable
(520.2 MHz) and about 12 ft from it (280.2 MHz). The recordings were replayed through the live averaging,
and the values between two samples were calculated as described above. The screenshots of the live window
show exactly what the program draws. The demo and the 12 ft picture were drawn by a separate script that
stretches the gray levels a little more. Nothing else was retouched.

## Color (experimental)

The three color channels reach the radio mixed into one signal. At a single frequency most colors look
just like some shade of gray. At a second frequency, from a different group of multiples, they mix
differently. After a test card has shown how a certain monitor and cable leak, two or more frequencies
together can tell a colored area from a gray one and pick the closest color from the palette of the
app's theme.

This finds areas the size of a button. It does not recover photos or colored text, and it depends on
knowing the theme. The code is in `src/rephos/colorize/`. It is not part of the live window yet.

## Neural networks (optional)

None of the pictures in the README went through a neural network. For recordings there are two:

- **DRUNet**, compatible with the checkpoint Deep-TEMPEST published. It was trained on 1600x900 screens
  recorded at 50 MHz and works best on recordings like that.
- **FoldNet**, a small network of our own (about 0.5 million parameters) for the live average. You train
  it yourself with `rephos train-fold`. So far it recovers layout, not readable text.

See [recordings and restoring](pipeline.md).

## Prior work

- W. van Eck, "Electromagnetic radiation from video display units: an eavesdropping risk?", Computers &
  Security, 1985.
- M. G. Kuhn, "Electromagnetic eavesdropping risks of flat-panel displays", PET 2004.
  [PDF](https://www.cl.cam.ac.uk/~mgk25/pet2004-fpd.pdf)
- P. De Meulemeester, B. Scheers, G. Vandenbosch, "A quantitative approach to eavesdrop video display
  systems exploiting multiple electromagnetic leakage channels", IEEE Trans. EMC, 2019.
- P. De Meulemeester, B. Scheers, G. Vandenbosch, "Reconstructing video images in color exploiting
  compromising video emanations", EMC Europe 2020.
- S. Fernández, E. Martínez, G. Varela, P. Musé, F. Larroca, "Deep-TEMPEST: Using Deep Learning to
  Eavesdrop on HDMI from its Unintended Electromagnetic Emanations", LADC 2024.
  [arXiv](https://arxiv.org/abs/2407.09717)
- D. Erdeljan, M. G. Kuhn, "Benefits of coherent demodulation for eavesdropping on HDMI emissions", EMC
  Europe 2024. [PDF](https://www.cl.cam.ac.uk/~mgk25/emc2024-coherent-demodulation.pdf)
- D. Erdeljan, M. G. Kuhn, "Multiband pixel colour classification from HDMI emissions", EMC Europe 2025.
  [PDF](https://www.cl.cam.ac.uk/~mgk25/emc2025-hdmi-classification.pdf)
