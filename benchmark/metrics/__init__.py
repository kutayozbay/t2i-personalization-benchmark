"""The thirteen metrics of the DreamBooth-Ext evaluation suite.

Grouped by the six families used by APEX (paper Sec. 4.1, Tab. 2):

===================  ==========================================================
Family               Metrics
===================  ==========================================================
Fidelity             :class:`DINOv2Metric`, :class:`CLIPIMetric`
Prompt adherence     :class:`CLIPScoreMetric`, :class:`VQAPromptMetric`
Preference quality   :class:`PickScoreMetric`, :class:`ImageRewardMetric`,
                     :class:`HPSv3Metric`
Style consistency    :class:`StyleLossMetric`, :class:`LPIPSMetric`
Diversity            :class:`VendiScoreMetric`, :class:`CMMDMetric`
Stability            CFS -- see :mod:`benchmark.metrics.cfs` and
                     ``scripts/compute_cfs.py``
===================  ==========================================================

Every metric exposes ``evaluate(gen_images, ref_images, prompts=None)`` and
returns a single float (NaN when it cannot be computed). Heavy models are
loaded in ``__init__``, so construct each metric once and reuse it.
"""
from benchmark.metrics.cfs import DINOv2Embedder, cosine_drift
from benchmark.metrics.distribution import CMMDMetric
from benchmark.metrics.diversity import VendiScoreMetric
from benchmark.metrics.identity import CLIPIMetric, DINOv2Metric
from benchmark.metrics.prompt import CLIPScoreMetric
from benchmark.metrics.quality import ImageRewardMetric
from benchmark.metrics.reward_advanced import (
    HPSv3Metric,
    PickScoreMetric,
    VQAPromptMetric,
)
from benchmark.metrics.style import LPIPSMetric, StyleLossMetric

__all__ = [
    "CLIPIMetric",
    "CLIPScoreMetric",
    "CMMDMetric",
    "DINOv2Embedder",
    "DINOv2Metric",
    "HPSv3Metric",
    "ImageRewardMetric",
    "LPIPSMetric",
    "PickScoreMetric",
    "StyleLossMetric",
    "VQAPromptMetric",
    "VendiScoreMetric",
    "cosine_drift",
]
