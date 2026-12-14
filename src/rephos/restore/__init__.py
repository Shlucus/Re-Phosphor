"""Stage 3: learned restoration.

Built: the minimal G1 path, pretrained DRUNet inference (drunet.py, preprocess.py, stage.py).
Next: degrade.py (synthetic forward model, domain-randomized), eval.py (OCR CER in
large/medium/body tiers vs raw, bicubic-raw and pretrained baselines), train.py (L1 +
gradient/edge loss). Backbones for the PoC: DRUNet + NAFNet only.
"""
