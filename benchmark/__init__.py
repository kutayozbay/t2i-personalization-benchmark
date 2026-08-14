"""DreamBooth-Ext: evaluation framework for text-to-image personalization.

Companion code for

    Benchmarking Personalization Methods for Text-to-Image Generation:
    Dataset, Metrics, and a Comprehensive Evaluation Framework.
    Kutay Ozbay, Yalin Bastanlar. ECCV 2026 ILR+G Workshop.

Three entry points:

- :mod:`benchmark.prompts` -- the 40 subjects, their context prompts, and the
  CFS probe pools.
- :mod:`benchmark.metrics` -- the thirteen metrics, six families.
- :mod:`benchmark.apex` -- the APEX composite index.

The metrics submodule pulls in torch, transformers and torchvision, so it is
not imported here; ``import benchmark.metrics`` explicitly when you need it.
"""
from benchmark import prompts
from benchmark.apex import compute_apex, compute_apex_table

__version__ = "1.0.0"

__all__ = ["compute_apex", "compute_apex_table", "prompts", "__version__"]
