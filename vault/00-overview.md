---
tags: [moc]
---
# Re-Phosphor - overview

**Status:** Phase A scaffold done (no-radio slice: capture -> raster -> stack). Next: physical
reality check (one real capture, raw CER), then Phase B minimal G1 path.

- Spec: [[roadmap]] -> `../TEMPEST_RECON_ROADMAP.md` (v1.5, authoritative)
- Kickoff: `../HANDOFF.md`
- Decisions: [[decisions/README]]
- Lab notebook: `captures/` (template: [[templates/capture]])
- Experiments + synthetic-vs-real CER gap: `experiments/` (template: [[templates/experiment]])

## Gates
| Gate | What | Status |
|---|---|---|
| G1 | restore lowers CER (large/medium tiers) vs raw, bicubic, pretrained DT | not started |
| G2 | stack cleaner than single frame | groundwork (synthetic only) |
| G3 | classifier >70% top-1 on 3+ apps | Phase D |
| G4 | one-shot end-to-end report | Phase D |
| G5 | second source via config only | file_replay works; SDR pending |

## Captures by body-text CER (Dataview)
```dataview
TABLE date, device, distance_m, stack_frames, cer_large, cer_medium, cer_body
FROM "captures" SORT cer_body ASC
```

Legal: own equipment or written-authorized engagement only.
