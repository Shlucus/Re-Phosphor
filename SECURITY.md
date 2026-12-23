# Security

## Problems in this program

Please report a security problem in Re-Phosphor privately, through
[Report a vulnerability](https://github.com/Shlucus/Re-Phosphor/security/advisories/new), and not in a
public issue. Fixes are made for the newest version only.

Two things to know when you use it:

- `rtl_tcp` has no password. Don't open its port to a network you don't trust; use a tunnel.
- Load model checkpoints only from people you trust.

## Leaking cables

That HDMI cables leak is a property of the hardware and has been public for decades. If you find a product
that leaks unusually strongly, contact its manufacturer. [Reducing leakage](docs/reducing-leakage.md) lists
what users can do.
