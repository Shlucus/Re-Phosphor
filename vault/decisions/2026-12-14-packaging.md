---
date: 2026-12-14
status: assumed   # confirm with Lucas
roadmap: 6.2, 13.3
---
# Packaging: conda environment.yml + pyproject.toml editable install
Conda carries Python 3.10 + SoapySDR + radio modules (no reliable PyPI wheels); `pip install -e .`
gives clean `import rephos` and the `rephos` CLI. Exact pins once the torch/CUDA stack is fixed.
