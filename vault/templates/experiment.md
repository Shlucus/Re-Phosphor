---
date: <% tp.date.now("YYYY-MM-DD") %>
model: drunet             # drunet | nafnet
checkpoint:
train_data: synthetic     # synthetic | synthetic+real
eval_split:               # held-out axes: monitor / font / app / sdr
ocr_engine: paddleocr     # must differ from any OCR used in the loss
cer_large:
cer_medium:
cer_body:
cer_worst_case:
cer_synth_only:           # synthetic-vs-real gap = first-class number, every run
cer_real_ft:
baseline_raw:
baseline_bicubic:
baseline_pretrained_dt:
git_sha:
tags: [experiment]
---
# Experiment <% tp.date.now("YYYY-MM-DD") %>
## Hypothesis
## Result
## Synthetic-vs-real gap
