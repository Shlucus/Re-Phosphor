# Reducing leakage

If you can read your own screen from across the desk, these measures help. Change one thing at a time
and measure again, because the effect differs a lot between setups.

- **Better, shorter cables.** Poor shielding and loose or bent connectors radiate far more.
- **Ferrite chokes** on the video cable, close to both ends. They reduce currents on the outside of the
  cable, a main source of radiation.
- **Distance.** Signal strength falls quickly. Keep sensitive screens away from shared walls, windows and
  public areas.
- **DisplayPort instead of HDMI or DVI.** It scrambles the pixel data, which defeats the methods used
  here. It is not immune: attacks with lab equipment have been published.
- **HDMI modes above 340 MHz**, such as 4K at 60 Hz, are scrambled too.
- **Color choices.** The leak depends on the exact color values of text and background. Some pairs give
  almost no contrast, and randomizing the lowest bits of each color makes averaging much harder
  ([Kuhn, 2004](https://www.cl.cam.ac.uk/~mgk25/pet2004-fpd.pdf)).
- **Certified equipment** (TEMPEST, SDIP-27) where the risk justifies the price.

None of these is a guarantee. A test with this program shows what a cheap radio can read, not what a
well-equipped attacker could.
