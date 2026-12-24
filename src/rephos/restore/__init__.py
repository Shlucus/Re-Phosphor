"""Stage 3: learned restoration.

Built: pretrained DRUNet inference (drunet.py, preprocess.py, stage.py).
Next: degrade.py (synthetic forward model, domain-randomized), eval.py (OCR CER in
large/medium/body tiers vs raw, bicubic-raw and pretrained baselines), train.py (L1 +
gradient/edge loss). Backbones considered: DRUNet and NAFNet.
"""
