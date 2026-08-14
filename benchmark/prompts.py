"""Loaders for the DreamBooth-Ext prompt sets and the CFS concept pools.

All prompt data lives in JSON under ``data/`` rather than in Python, so that
non-Python tooling can consume it and so that a diff to the benchmark is a diff
to data rather than to code:

===============================================  ============================
``data/prompts/eval_prompts.json``               4 context prompts x 40 subjects
``data/prompts/subject_classes.json``            subject -> class token
``data/prompts/caption_prefixes.json``           subject -> caption prefix
``data/cfs/far_concepts.json``                   the 60-concept far-probe pool
``data/cfs/near_class_overrides.json``           subject -> near-class substitute
===============================================  ============================

Prompts carry the literal placeholder ``TOK`` where the trigger token belongs.
Substitute your own with :func:`apply_trigger`; do not assume ``TOK`` is what a
given adapter was trained with (ours use ``zjw``).
"""
from __future__ import annotations

import functools
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List

__all__ = [
    "DATA_DIR",
    "PLACEHOLDER",
    "apply_trigger",
    "caption_prefix",
    "far_concept_for_subject",
    "far_concept_prompts",
    "load_far_concepts",
    "load_near_class_overrides",
    "load_prompts",
    "near_class_for_subject",
    "prompts_for_subject",
    "subject_class",
    "subjects",
]

#: Repository ``data/`` directory.
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

#: Placeholder standing in for the trigger token inside every prompt.
PLACEHOLDER = "TOK"


def _load(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


@functools.lru_cache(maxsize=None)
def load_prompts() -> Dict[str, dict]:
    """Return the full prompt table: ``subject -> {source, class, prompts}``.

    ``source`` is ``"dreambooth"`` for the 30 subjects of the original
    DreamBooth release and ``"ours"`` for the 10 objects we photographed.
    """
    return _load(DATA_DIR / "prompts" / "eval_prompts.json")


def subjects(source: str | None = None) -> List[str]:
    """List the benchmark subjects, optionally filtered by ``source``.

    Args:
        source: ``"dreambooth"``, ``"ours"``, or ``None`` for all 40.
    """
    table = load_prompts()
    if source is None:
        return list(table)
    if source not in {"dreambooth", "ours"}:
        raise ValueError(f"source must be 'dreambooth', 'ours' or None, got {source!r}")
    return [name for name, entry in table.items() if entry["source"] == source]


def prompts_for_subject(subject: str) -> List[str]:
    """Return the 4 context prompts for ``subject``, with ``TOK`` unsubstituted."""
    table = load_prompts()
    if subject not in table:
        raise KeyError(f"unknown subject {subject!r}; see benchmark.prompts.subjects()")
    return list(table[subject]["prompts"])


def subject_class(subject: str) -> str:
    """Return the class token for ``subject`` (e.g. ``"sneaker"`` for ``shiny_sneaker``)."""
    return load_prompts()[subject]["class"]


def caption_prefix(subject: str) -> str:
    """Return the training-caption prefix, e.g. ``"photo of TOK sneaker, "``."""
    return f"photo of {PLACEHOLDER} {subject_class(subject)}, "


def apply_trigger(prompt: str | List[str], trigger: str):
    """Replace the ``TOK`` placeholder with an actual trigger token.

    Accepts a single prompt or a list, and returns the same shape.
    """
    if isinstance(prompt, str):
        return prompt.replace(PLACEHOLDER, trigger)
    return [p.replace(PLACEHOLDER, trigger) for p in prompt]


# ── CFS probe pools ───────────────────────────────────────────────────────────

@functools.lru_cache(maxsize=None)
def load_far_concepts() -> List[dict]:
    """Return the 60-concept far-probe pool as ordered ``{article, concept, context}``.

    Order is significant: :func:`far_concept_for_subject` samples from this list
    by index, so reordering it would silently change which concept probes which
    subject and break comparability with published CFS numbers.
    """
    return _load(DATA_DIR / "cfs" / "far_concepts.json")


@functools.lru_cache(maxsize=None)
def load_near_class_overrides() -> Dict[str, str]:
    """Return ``subject -> near-class substitute`` for the compositional probe.

    The substitute is a different specific item from the same broad category
    (``stapler -> tape dispenser``), so the probe asks the adapter to place its
    subject next to a sibling rather than re-invoking the trained class word.
    """
    return _load(DATA_DIR / "cfs" / "near_class_overrides.json")


def _subject_seed(subject: str) -> int:
    """Deterministic per-subject seed (paper Sec. 4.2: "a fixed hash function")."""
    return int(hashlib.sha256(subject.encode()).hexdigest()[:8], 16)


def far_concept_for_subject(subject: str) -> dict:
    """Select ``subject``'s far-probe concept deterministically.

    The concept is drawn from the 60-entry pool via a seed derived from the
    subject name, so every run of every method probes a given subject with the
    same unrelated concept. Nothing here depends on wall-clock time or on the
    global RNG state.
    """
    pool = load_far_concepts()
    return random.Random(_subject_seed(subject)).sample(pool, 1)[0]


def far_concept_prompts(subject: str) -> List[str]:
    """Return the three far-probe prompt templates for ``subject``'s concept.

    ``compute_cfs.py`` uses the first (``"a photo of an elephant"``); the other
    two exist for anyone wanting to average the probe over phrasings.
    """
    entry = far_concept_for_subject(subject)
    article, concept, context = entry["article"], entry["concept"], entry["context"]
    return [
        f"a photo of {article} {concept}",
        f"a photo of {article} {concept} {context}",
        f"a studio photo of {article} {concept}",
    ]


def near_class_for_subject(subject: str) -> str:
    """Return the near-class substitute used in ``subject``'s compositional probe."""
    overrides = load_near_class_overrides()
    if subject not in overrides:
        raise KeyError(f"no near-class override for subject {subject!r}")
    return overrides[subject]
