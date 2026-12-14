"""Stage 3: learned restoration. PHASE B - not built yet.

Next: minimal G1 path = magnitude stack -> pretrained Deep-TEMPEST DRUNet inference (drunet.py),
then degrade.py (synthetic forward model, domain-randomized), eval.py (OCR CER in large/medium/body
tiers vs raw, bicubic-raw and pretrained-DT baselines), train.py (L1 + gradient/edge loss).
Backbones for the PoC: DRUNet + NAFNet only. Restormer / burst restore are post-G1.
"""
