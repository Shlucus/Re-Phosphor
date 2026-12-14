# Re-Phosphor — Handoff / Kickoff Brief

> Read this first, then `TEMPEST_RECON_ROADMAP.md` (the authoritative spec), then the `vault/`.
> This note explains what the project is, the decisions behind the doc, and how to start. It does
> not replace the roadmap; it orients you to it.

---

## What this is (one paragraph)
Re-Phosphor reconstructs what is on a target monitor by capturing the unintended electromagnetic
emanations from its HDMI cable (a TEMPEST / van Eck attack) with a software-defined radio, then
cleans the noisy result into a readable image with a deep-learning pipeline. It sits downstream of
gr-tempest / TempestSDR (which do the SDR capture and rastering) and extends the open-source
Deep-TEMPEST work. Repo: `github.com/Shlucus/Re-Phosphor`. Package/CLI: `rephos`.

## Where things stand
- **Repo:** created (`Shlucus/Re-Phosphor`), currently just a seed README.
- **Vault:** created (Obsidian, in-repo `vault/`). See roadmap 5.1 for layout + the capture/experiment
  note templates. Use it as the lab notebook from day one.
- **Hardware the owner has now:** a ClockworkPi uConsole with a built-in RTL-SDR (HackerGadgets AIO
  board, 7 SMA ports), and an RTX 3060 12GB / 16GB-RAM desktop for processing.
- **Hardware planned:** a HackRF One (+ 10 MHz TCXO/GPSDO on CLKIN), a directional log-periodic
  antenna (~400-1000 MHz), a low-noise-figure LNA at the feedpoint, and a band-pass filter.
- **Code:** not started. Begin at Phase A.

## The pipeline in one line
capture -> raster -> stack (latency-budget slider + scene-change reset) -> restore (DRUNet/NAFNet)
-> classify app -> colorize -> upscale -> report. Capture can run on the uConsole (streaming IQ to
the PC); the heavy AI runs on the 3060.

---

## Decisions made in conversation (the "why" behind the doc)
These are settled; the roadmap reflects them. Context so you do not relitigate:

1. **Target 1080p, but set honest expectations.** Real screens are 1080p. BUT horizontal resolution
   is fixed at capture by RF bandwidth and no model can recover it. HackRF (20 MHz) gives layout +
   large text + partial medium text; **clean body text at 1080p needs a USRP B200mini**, not HackRF.
   RTL-SDR is the dev/large-text tier (develop at 480p on it). This is the single most important
   expectation to hold: do not promise HackRF body-text at 1080p.
2. **Minimal G1 path first.** Before any training: gr-tempest raster -> magnitude sigma-clip stack
   -> pretrained Deep-TEMPEST DRUNet inference. This reproduces a measured CER drop in days and
   de-risks the premise. Everything else is optimization on top.
3. **PoC scope is deliberately small.** Restormer, burst restore, GAN domain adaptation, OCR/CTC
   loss, and phase-coherent complex stacking are all DEFERRED to post-G1. PoC backbones = DRUNet
   (warm-start) + NAFNet only. PoC loss = L1 + gradient/edge. Reason: aiming for too much before a
   working demo is how this project dies without ever showing a product. Protect the demo.
4. **The north-star (post-G1, hooks reserved, do NOT build for the demo):** semantic reconstruction.
   Decode text directly from the signal (ASR-style, language prior reads what the eye cannot), then
   re-typeset crisp text back into the restored layout. A simple open-source version of this is
   PARSeq/PaddleOCR; test it as the baseline. Guardrail: any re-rendered text MUST carry per-character
   confidence to the pixels (flag/dim uncertain chars) and be watermarked "reconstructed" -- a crisp
   wrong password looks like ground truth. See roadmap 3.4 + Section 10.
5. **Cross-rig support via SoapySDR.** One capture backend covers RTL-SDR, HackRF, USRP; plus an
   rtl_tcp/offload backend and a file-replay backend (so the whole pipeline runs with no radio).
6. **Hardware front end:** antenna -> band-pass -> LNA (at feedpoint) -> short coax -> SDR. For
   TEMPEST, noise figure and blocker rejection matter more than raw gain; the 8-bit HackRF is
   bandwidth-limited, not bit-depth-limited, in clean dev conditions.
7. **Two design-review passes already happened.** The roadmap is v1.5, hardened for result quality
   and scoped for a reachable demo. Trust the "Resolved" blocks in Section 13.

## Hard truths to keep in mind (so results are good, not just shipped)
- **Sim-to-real transfer is the top risk.** Train on domain-randomized synthetic degradation, then
  fine-tune on real pairs, and track the synthetic-vs-real CER gap every run. Do the Phase A physical
  reality check EARLY (one real capture, measure raw CER) before heavy model work.
- **GT->capture registration is a fatal detail.** Real training pairs must be sub-pixel aligned
  (offset + non-square scale) or the model learns mush. Build this into the capture harness.
- **Never use generic upscalers (Real-ESRGAN) to read text** -- they invent fake glyphs. Restoration
  must be trained on the anisotropic TEMPEST degradation, judged by OCR CER, not PSNR.
- **Determinism:** the latency-budget stacking is live-only; pin `n_frames` in replay/CI/eval.

## Open decisions (safe to default; confirm with the owner when convenient)
- Raster path: **offline-from-IQ** recommended (reproducible) vs live gr-tempest frame dump.
- Packaging: conda `environment.yml` + `pyproject.toml` editable install recommended.
- Classifier target apps: pick 3-5 (e.g. VS Code, a terminal, a browser).
(Repo name/host is settled: `Shlucus/Re-Phosphor`, package `rephos`.)

## How to start (first session)
1. Read `TEMPEST_RECON_ROADMAP.md` fully, then skim the vault.
2. Scaffold Phase A: repo structure (roadmap Section 5), config schema, CLI, pipeline orchestrator,
   I/O + hashing + sidecars, `FileReplayBackend`, the stack stage, and the tests. No radio needed.
3. Build the minimal G1 path and the synthetic degradation generator next (Phase B).
4. Write capture/experiment notes into the vault as you go, from the templates.
5. Surface the open decisions above before locking anything that would force a refactor.

## Legal / scope (non-negotiable)
All capture is on the owner's own equipment or an explicitly authorized, written-consent engagement.
Through-wall or any capture of a screen that is not the owner's or in-scope is interception. Put this
in the README and the report footer.

---

### TL;DR for the agent
Read the roadmap, start at Phase A with the no-radio vertical slice, build the minimal G1 path
(raster -> magnitude stack -> pretrained DRUNet) before any training, and keep everything in the
"Beyond PoC" list OUT of scope until G1 holds on real data. Target 1080p but expect HackRF to deliver
large text, not body text. Log every capture and experiment in the vault.
