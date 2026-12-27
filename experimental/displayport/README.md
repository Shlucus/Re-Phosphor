# DisplayPort (experimental)

Gets a still picture out of a radio recording of a DisplayPort cable. This lives on its own branch and is
not part of `rephos`: nothing here is installed or started by it.

Only use it on equipment you own or have written permission to test.

```bash
pip install -e .
python experimental/displayport/dp_decode.py recording.cu8 --fs 2.5e6 --freq 350e6 --out picture.png
```

It saves `picture.png` and `picture_control.png`. The control is read with a wrong scrambler position and
must look like noise. If it doesn't, don't trust the picture.

- `--mode width,height,h_total,v_total,pixel_clock` and `--link` must match the screen. The default is
  800x600 at 60 Hz on one lane at 1.62 Gbit/s.
- The page must stand still while recording. A longer recording gives a cleaner picture.
- `--blocks 16` or more helps to lock on to weak signals.

## No picture? Look for the link first

```bash
cd experimental/displayport
python dp_find.py --help                                          # quick look at every link speed
python dp_deep.py recording.cu8 --fs 2.5e6 --freq 350e6           # weak link, adds up the whole recording
python dp_comb.py recording.cu8 --fs 2.5e6 --freq 350e6           # weak link with a spread clock
```

`dp_deep.py` and `dp_comb.py` only know the default mode and link. They print a signal and a control
score: a real link scores 8 or more while its control stays near 5 to 6. `dp_comb.py` is slow;
`--gpu cuda` runs it on a graphics card and needs torch. If the link uses a spread clock, add `--spread`
to `dp_decode.py`. That needs a stronger signal than a steady clock does.

Not supported yet: DisplayPort 2.x, compressed video (DSC) and HDCP.

Tests: `python -m pytest experimental/displayport`
