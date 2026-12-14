---
date: 2026-12-14
status: assumed   # confirm with Lucas
roadmap: 7.2, 13.2
---
# Raster path: offline-from-IQ
Record IQ to `.cf32`, raster afterwards. Reproducible, cacheable, and iterable without the radio.
Live gr-tempest frame dump stays possible later via `raster.method: import_frames`.
Phase A ships a naive `builtin` numpy rasterizer for the synthetic sample only (no sync tracking);
real captures go through deep-tempest's gr-tempest fork (`raster.method: gr_tempest`, Phase B).
