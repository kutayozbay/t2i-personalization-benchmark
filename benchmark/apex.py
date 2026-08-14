"""APEX -- Aggregate Personalization Evaluation indeX.

Reference implementation of Sec. 4.3 of

    Benchmarking Personalization Methods for Text-to-Image Generation:
    Dataset, Metrics, and a Comprehensive Evaluation Framework.
    Kutay Ozbay, Yalin Bastanlar. ECCV 2026 ILR+G Workshop.

APEX folds thirteen metrics from six families into one number. Two properties
matter and are the reason for the design:

1. **Fixed reference ranges, not min-max over the comparison set.** Each metric
   is normalised with a range fixed *a priori* (:data:`REFERENCE_RANGES`), so a
   normalised value is absolute. Adding or removing a method never changes the
   scores of the others, and a score computed today is comparable with one
   computed by someone else tomorrow.

2. **Geometric means throughout.** A method cannot buy its way out of a weak
   family with a strong one; every family has to be at least adequate. The
   floor ``EPS`` keeps a single zero from annihilating the product.

The pipeline, given raw per-method metric values::

    normalise (Eq. 2)  ->  six family scores  ->  APEX (Eq. 3)
                                                    |
                       cost signals (Eq. 4-6)  ->  APEX_E (Eq. 7)

Usage::

    from benchmark.apex import compute_apex

    scores = compute_apex({
        "dinov2": 0.741, "clip_i": 0.863,
        "clip_t": 0.312, "vqa": 0.913,
        "pickscore": 0.209, "imagereward": 0.184, "hpsv3": 6.260,
        "styleloss": 1.195, "lpips": 0.602,
        "vendi": 1.344, "cmmd": 0.099,
        "cfs_ext": 0.288, "cfs_vqa": 0.387,
    })
    scores["apex"]  # -> float

See ``scripts/compute_apex.py`` for the command-line entry point, and
``docs/APEX.md`` for the equations alongside the code.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Optional, Sequence

__all__ = [
    "EPS",
    "IDEAL_STABILITY",
    "LAMBDA",
    "LOWER_IS_BETTER",
    "REFERENCE_RANGES",
    "compute_apex",
    "compute_apex_table",
    "cost_scores",
    "family_scores",
    "normalize_metric",
]

#: Floor applied after normalisation (Eq. 2). Prevents any single metric from
#: collapsing a geometric mean to exactly zero.
EPS = 0.01

#: Weight of the efficiency discount in Eq. 7. Cost influences the ranking but
#: cannot dominate it: the discount is bounded by 5%.
LAMBDA = 0.05

#: Fixed normalisation range ``[l_M, u_M]`` per metric (Eq. 2).
#:
#: Bounded metrics take their natural range. Vendi is bounded by the number of
#: generated images per prompt set (N = 4 in our protocol). The three unbounded
#: metrics -- HPSv3, ImageReward and Style Loss -- take the operating ranges
#: fixed in Sec. 4.3.
#:
#: ``styleloss`` is expressed in units of 1e-4, i.e. pass ``raw_style_loss * 1e4``
#: exactly as Tab. 6 of the paper reports it.
REFERENCE_RANGES: Dict[str, tuple] = {
    # Fidelity
    "dinov2": (0.0, 1.0),
    "clip_i": (0.0, 1.0),
    # Prompt adherence
    "clip_t": (0.0, 1.0),
    "vqa": (0.0, 1.0),
    # Preference quality
    "pickscore": (0.0, 1.0),
    "imagereward": (-2.0, 2.0),
    "hpsv3": (0.0, 15.0),
    # Style consistency
    "styleloss": (0.0, 3.0),
    "lpips": (0.0, 1.0),
    # Diversity
    "vendi": (1.0, 4.0),
    "cmmd": (0.0, 2.0),
    # Stability
    "cfs_ext": (0.0, 1.0),
    "cfs_vqa": (0.0, 1.0),
}

#: Metrics for which a lower raw value is better. These are inverted during
#: normalisation so that higher always means better afterwards.
LOWER_IS_BETTER = frozenset({"styleloss", "lpips", "cmmd", "cfs_ext"})

#: Raw CFS values that yield the ideal stability score ``S = 1``.
#:
#: Training-free methods (inference-time adapters, image-to-image models) do not
#: modify model weights, so CFS is undefined for them (Sec. 4.2) and the paper
#: grants them the ideal stability term by construction. Merge this mapping into
#: their metrics to reproduce Tab. 8::
#:
#:     compute_apex({**metrics, **IDEAL_STABILITY})
#:
#: Note the asymmetry that makes this easy to get wrong by hand: ``cfs_ext``
#: measures drift and is lower-is-better, so its ideal raw value is ``0.0``,
#: while ``cfs_vqa`` measures compositional capacity and its ideal is ``1.0``.
#: As the paper's limitations note says, APEX values obtained this way are
#: upper bounds and should be read as such.
IDEAL_STABILITY: Dict[str, float] = {"cfs_ext": 0.0, "cfs_vqa": 1.0}

#: Family name -> the metrics whose unweighted geometric mean forms it (Sec. 4.3).
FAMILIES: Dict[str, tuple] = {
    "F": ("dinov2", "clip_i"),
    "P": ("clip_t", "vqa"),
    "R": ("pickscore", "imagereward", "hpsv3"),
    "Y": ("styleloss", "lpips"),
    "D": ("vendi", "cmmd"),
    "S": ("cfs_ext", "cfs_vqa"),
}

#: Human-readable family labels, in APEX order.
FAMILY_LABELS: Dict[str, str] = {
    "F": "Fidelity",
    "P": "Prompt adherence",
    "R": "Preference quality",
    "Y": "Style consistency",
    "D": "Diversity",
    "S": "Stability",
}

#: The four cost signals of Eq. 4, mapped to the compression applied to each.
COST_SIGNALS: Dict[str, str] = {
    "adapter_size_mb": "log1p",   # x1 = log(1 + s)
    "train_seconds": "sqrt",      # x2 = sqrt(t_tr)
    "backbone_params": "log",     # x3 = log(p_gen)
    "gen_seconds": "sqrt",        # x4 = sqrt(t_gen)
}


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def normalize_metric(metric: str, value: float) -> float:
    """Normalise one raw metric value to ``[EPS, 1]`` -- Eq. (2).

    For higher-is-better metrics::

        x_tilde = min(max((x - l) / (u - l), eps), 1)

    and for lower-is-better metrics the numerator becomes ``(u - x)``, so that
    after normalisation higher always means better.

    Args:
        metric: Key into :data:`REFERENCE_RANGES`.
        value: Raw metric value, on the scale the paper reports it
            (PickScore on its native cosine scale, Style Loss scaled by 1e4).

    Returns:
        The normalised value, or NaN if ``value`` is missing.

    Raises:
        KeyError: If ``metric`` has no fixed reference range.
    """
    if metric not in REFERENCE_RANGES:
        raise KeyError(
            f"no fixed reference range for metric {metric!r}; "
            f"known metrics: {sorted(REFERENCE_RANGES)}"
        )
    if _is_missing(value):
        return float("nan")

    lo, hi = REFERENCE_RANGES[metric]
    span = hi - lo
    raw = (hi - float(value)) / span if metric in LOWER_IS_BETTER else (float(value) - lo) / span
    return min(max(raw, EPS), 1.0)


def _geometric_mean(values: Sequence[float]) -> float:
    """Unweighted geometric mean, propagating NaN if any input is missing."""
    if not values or any(_is_missing(v) for v in values):
        return float("nan")
    return math.exp(sum(math.log(v) for v in values) / len(values))


def family_scores(metrics: Mapping[str, float]) -> Dict[str, float]:
    """Compute the six family scores F, P, R, Y, D, S from raw metric values.

    Each family score is the unweighted geometric mean of its normalised
    metrics, e.g. ``F = (DINOv2 * CLIP-I) ** (1/2)``.

    A family whose metrics are all absent scores NaN and is dropped from the
    APEX geometric mean, so a method with no CFS measurement is ranked on the
    five families it does have. To instead reproduce the paper's convention of
    granting training-free methods the ideal stability term, merge
    :data:`IDEAL_STABILITY` into their metrics.
    """
    out: Dict[str, float] = {}
    for family, keys in FAMILIES.items():
        normalised = [normalize_metric(k, metrics.get(k)) for k in keys]
        out[family] = _geometric_mean(normalised)
    return out


def cost_scores(
    rows: Sequence[Mapping[str, float]],
) -> list:
    """Compute the efficiency cost ``c`` in ``[0, 1]`` for each row -- Eq. (4)-(6).

    The four cost signals span several orders of magnitude, so sizes and counts
    are compressed with a logarithm and times with a square root (Eq. 4), each
    signal is min-max normalised **independently** across the methods under
    comparison (Eq. 5), and ``c`` is their mean (Eq. 6).

    Normalising each signal separately is essential: the four quantities are in
    different units, and a single normalisation over their sum would let the
    largest-scaled signal dominate.

    Args:
        rows: One mapping per method, with any of the keys in
            :data:`COST_SIGNALS`. Rows missing a signal contribute NaN for it
            and it is skipped in their mean.

    Returns:
        A list of ``c`` values aligned with ``rows``. A row with no usable
        signal at all gets ``0.0`` (no discount).
    """
    compressed: Dict[str, list] = {}
    for signal, transform in COST_SIGNALS.items():
        column = []
        for row in rows:
            value = row.get(signal)
            if _is_missing(value) or float(value) < 0:
                column.append(float("nan"))
                continue
            value = float(value)
            if transform == "log1p":
                column.append(math.log1p(value))
            elif transform == "sqrt":
                column.append(math.sqrt(value))
            else:  # "log"
                column.append(math.log(value) if value > 0 else float("nan"))
        compressed[signal] = column

    # Eq. (5): min-max per signal, across the methods under comparison.
    normalised: Dict[str, list] = {}
    for signal, column in compressed.items():
        present = [v for v in column if not _is_missing(v)]
        if not present:
            normalised[signal] = [float("nan")] * len(column)
            continue
        lo, hi = min(present), max(present)
        if hi == lo:
            normalised[signal] = [
                float("nan") if _is_missing(v) else 0.0 for v in column
            ]
            continue
        normalised[signal] = [
            float("nan") if _is_missing(v) else (v - lo) / (hi - lo) for v in column
        ]

    # Eq. (6): mean of the available normalised signals.
    costs = []
    for i in range(len(rows)):
        available = [
            normalised[signal][i]
            for signal in COST_SIGNALS
            if not _is_missing(normalised[signal][i])
        ]
        costs.append(sum(available) / len(available) if available else 0.0)
    return costs


def compute_apex(
    metrics: Mapping[str, float],
    cost: Optional[float] = None,
) -> Dict[str, float]:
    """Compute APEX for a single method -- Eq. (3) and (7).

    Args:
        metrics: Raw metric values keyed by the names in
            :data:`REFERENCE_RANGES`. Missing metrics are tolerated; a family
            with no values at all is dropped from the geometric mean.
        cost: Efficiency cost ``c`` in ``[0, 1]`` from :func:`cost_scores`.
            When given, ``apex_e = apex * (1 - LAMBDA * c)`` is also returned.
            Leave it ``None`` for training-free methods, which perform no
            per-subject training and for which APEX_E is undefined.

    Returns:
        The six family scores under keys ``F, P, R, Y, D, S``, plus ``apex``
        and -- when ``cost`` is given -- ``cost`` and ``apex_e``.
    """
    scores = family_scores(metrics)
    present = [v for v in scores.values() if not _is_missing(v)]
    apex = _geometric_mean(present) if present else float("nan")

    result: Dict[str, float] = dict(scores)
    result["apex"] = apex

    if cost is not None and not _is_missing(cost):
        result["cost"] = float(cost)
        result["apex_e"] = apex * (1.0 - LAMBDA * float(cost))
    return result


def compute_apex_table(
    rows: Iterable[Mapping[str, float]],
    method_key: str = "method",
) -> list:
    """Compute APEX for several methods at once, including APEX_E.

    Cost normalisation (Eq. 5) is by definition relative to the set of methods
    being compared, so ``APEX_E`` is only meaningful when the whole comparison
    set is scored together -- which is what this function does. ``APEX`` itself
    uses fixed ranges and is unaffected by the composition of the set.

    Args:
        rows: One mapping per method: an identifier under ``method_key``, the
            raw metric values, and optionally the cost signals of
            :data:`COST_SIGNALS`.
        method_key: Key holding the method identifier.

    Returns:
        One result dict per input row, each carrying the method identifier,
        the six family scores, ``apex``, and (for rows with at least one cost
        signal) ``cost`` and ``apex_e``.
    """
    rows = list(rows)
    trainable = [
        any(not _is_missing(row.get(s)) for s in COST_SIGNALS) for row in rows
    ]

    # Eq. (5) is min-max across the methods under comparison; rows without any
    # cost signal (training-free methods) must not shift that range.
    cost_rows = [row for row, is_trainable in zip(rows, trainable) if is_trainable]
    costs = iter(cost_scores(cost_rows)) if cost_rows else iter(())

    results = []
    for row, is_trainable in zip(rows, trainable):
        cost = next(costs) if is_trainable else None
        result = {method_key: row.get(method_key)}
        result.update(compute_apex(row, cost=cost))
        results.append(result)
    return results
