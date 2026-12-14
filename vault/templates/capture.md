---
date: <% tp.date.now("YYYY-MM-DD") %>
device: hackrf            # rtlsdr | hackrf | b200mini
distance_m:
through_wall: false
authorized: own-equipment # own-equipment | engagement-<id>; never blank
harmonic: 3
center_freq_mhz:
sample_rate_msps:
stack_frames:
antenna: lpda-400-1000
lna: true
iq_sha256:                # from capture_meta.json; ties the note to the capture file
run_manifest:             # path to runs/<name>/run_manifest.json
cer_large:
cer_medium:
cer_body:
tags: [capture]
---
# Capture <% tp.date.now("YYYY-MM-DD") %>
## Setup
Target monitor / cable / resolution:
Front end (antenna -> BPF -> LNA -> SDR):
## Result
Raw vs stacked (link previews, do NOT commit IQ or images here):
## Notes / next
