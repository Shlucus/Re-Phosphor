# Choosing a radio

## Bandwidth decides the detail

How much horizontal detail you can see is fixed by how many MHz the radio hears at once. Averaging
makes the picture cleaner, but it can't add detail that was never received. Vertical detail is not
affected: every line of the screen is a line of the picture.

| Radio | Bandwidth used | Pixels per sample at 800x600 | At 1920x1080 | Expect at 1080p |
|---|---|---|---|---|
| RTL-SDR | 2.5 MHz | 16 | 59 | layout, very large text |
| HackRF One | 20 MHz | 2 | 7.4 | large text, maybe medium text |
| USRP B200mini | 50 MHz | 0.8 | 3 | small text |

Only the RTL-SDR row has been tested here. The other two are calculated from the bandwidth, together
with what others have published. Letters need to be several samples wide to be readable, so lowering
the monitor's resolution helps as much as a better radio.

The live view runs a HackRF at 16 MHz where the computer is fast enough for that, and at 8 or 4 MHz where
it isn't. It measures that at the start. About three quarters of it is picture: the radio's own filter takes
the edges away. 20 MHz (`--rate 20e6`) was hardly sharper in our tests, for a quarter more work.

Every kind of radio starts with settings of its own: how fast it listens, its gain, and which view suits it.
A HackRF starts in the Phase view, because with this much bandwidth the strength of the signal alone hides
most letters. An RTL-SDR starts in the Strength view.

`rephos info -c CONFIG` does this calculation for any setup.

## Antenna and placement

- Start with the antenna touching or right beside the HDMI cable, close to a plug. The signal drops very
  fast over the first centimeters.
- The best frequency changes with the position, sometimes from 300 to 700 MHz within half a meter. The
  program finds it again by itself.
- Any antenna that covers roughly 100 to 1000 MHz will do for a first try.
- Keep the receiving computer away from the antenna. It leaks too.

## Before you buy an amplifier

An amplifier only helps when the radio's own noise is the limit. To check, compare the noise with the
antenna connected and disconnected. If it rises clearly with the antenna on, you are already hearing the
room, and an amplifier will make both the leak and the room louder. Near FM transmitters, a filter that
blocks 88 to 108 MHz often does more.
