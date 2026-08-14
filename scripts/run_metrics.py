#!/usr/bin/env python3
"""Score generated images against their reference subjects.

Runs eleven of the thirteen benchmark metrics -- everything except the two CFS
probes, which need paired base/adapter generation and live in
``scripts/compute_cfs.py``:

===================  ===================================================
Fidelity             DINOv2, CLIP-I
Prompt adherence     CLIP-T, VQA
Preference quality   PickScore, ImageReward, HPSv3
Style consistency    Style Loss, LPIPS
Diversity            Vendi, CMMD
===================  ===================================================

INPUT LAYOUT
------------
One directory per method, one per subject, one per prompt::

    <generations_dir>/<method>/<subject>/prompt_00/
        image_00_seed42.png
        prompt.txt                 # or generation_config.json with a "prompt" key

Reference images come from ``<dataset_dir>/<subject>/``, which should hold the
10 subjects in ``data/new_objects/`` plus the 30 DreamBooth subjects fetched
with ``data/get_dreambooth.sh``.

OUTPUT
------
One CSV row per (method, subject, prompt), with a column per metric. Feed it to
``scripts/aggregate_results.py`` to get per-method means, then to
``scripts/compute_apex.py`` for the APEX ranking.

USAGE
-----
    # Everything, all metrics
    python scripts/run_metrics.py \\
        --generations_dir generations \\
        --dataset_dir data/subjects \\
        --output_csv results/metrics.csv

    # A subset, and only the cheap metrics
    python scripts/run_metrics.py \\
        --generations_dir generations --dataset_dir data/subjects \\
        --methods lora loha --subjects cap water_bottle \\
        --metrics dinov2 clip_i clip_t \\
        --output_csv results/metrics_quick.csv

Each metric loads its own model, so restricting ``--metrics`` is the way to keep
a quick run quick. Rows already present in ``--output_csv`` are skipped, so an
interrupted sweep can simply be re-run.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

#: metric key -> (CSV column, factory). Factories are called once per run, so a
#: metric's model is only downloaded and loaded if it was actually requested.
METRICS = {
    "dinov2": ("DINOv2", lambda d: _import("identity", "DINOv2Metric")(device=d)),
    "clip_i": ("CLIP-I", lambda d: _import("identity", "CLIPIMetric")(device=d)),
    "clip_t": ("CLIP-T", lambda d: _import("prompt", "CLIPScoreMetric")(device=d)),
    "vqa": ("VQA", lambda d: _import("reward_advanced", "VQAPromptMetric")(device=d)),
    "pickscore": ("PickScore", lambda d: _import("reward_advanced", "PickScoreMetric")(device=d)),
    "imagereward": ("ImageReward", lambda d: _import("quality", "ImageRewardMetric")()),
    "hpsv3": ("HPSv3", lambda d: _import("reward_advanced", "HPSv3Metric")(device=d)),
    "styleloss": ("Style Loss", lambda d: _import("style", "StyleLossMetric")(device=d)),
    "lpips": ("LPIPS", lambda d: _import("style", "LPIPSMetric")(device=d)),
    "vendi": ("Vendi Score", lambda d: _import("diversity", "VendiScoreMetric")(device=d)),
    "cmmd": ("CMMD", lambda d: _import("distribution", "CMMDMetric")(device=d)),
}


def _import(module: str, name: str):
    """Import a metric class lazily, so unused ones cost nothing."""
    import importlib

    return getattr(importlib.import_module(f"benchmark.metrics.{module}"), name)


def list_images(directory: Path, limit: int = 0) -> List[Image.Image]:
    """Load images from ``directory``, sorted by filename for reproducibility."""
    paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if limit > 0:
        paths = paths[:limit]
    images = []
    for path in paths:
        try:
            images.append(Image.open(path).convert("RGB"))
        except OSError as exc:
            logger.warning("Could not read %s: %s", path, exc)
    return images


def read_prompt(run_dir: Path) -> str:
    """Read a prompt run's text from ``prompt.txt`` or ``generation_config.json``."""
    prompt_txt = run_dir / "prompt.txt"
    if prompt_txt.exists():
        text = prompt_txt.read_text(encoding="utf-8").strip()
        if text:
            return text

    config = run_dir / "generation_config.json"
    if config.exists():
        try:
            data = json.loads(config.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            logger.warning("Malformed %s: %s", config, exc)
            return ""
        for key in ("prompt", "input_prompt"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def find_runs(
    generations_dir: Path,
    methods: Optional[List[str]],
    subjects: Optional[List[str]],
) -> List[Tuple[str, str, Path]]:
    """Enumerate ``(method, subject, prompt_dir)`` triples under ``generations_dir``.

    A prompt directory is any subject subdirectory that directly contains
    images. A subject directory holding images itself (no per-prompt nesting) is
    accepted too, and reported as prompt run ``"."``.
    """
    runs = []
    for method_dir in sorted(p for p in generations_dir.iterdir() if p.is_dir()):
        if methods and method_dir.name not in methods:
            continue
        for subject_dir in sorted(p for p in method_dir.iterdir() if p.is_dir()):
            if subjects and subject_dir.name not in subjects:
                continue
            prompt_dirs = sorted(
                p for p in subject_dir.iterdir()
                if p.is_dir() and any(f.suffix.lower() in IMAGE_EXTS for f in p.iterdir() if f.is_file())
            )
            if not prompt_dirs and any(
                f.suffix.lower() in IMAGE_EXTS for f in subject_dir.iterdir() if f.is_file()
            ):
                prompt_dirs = [subject_dir]
            for prompt_dir in prompt_dirs:
                runs.append((method_dir.name, subject_dir.name, prompt_dir))
    return runs


def parse_args():
    parser = argparse.ArgumentParser(
        description="Score generated images against their reference subjects.",
    )
    parser.add_argument("--generations_dir", required=True,
                        help="Root holding <method>/<subject>/<prompt_run>/ images")
    parser.add_argument("--dataset_dir", required=True,
                        help="Root holding <subject>/ reference images")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--metrics", nargs="+", default=sorted(METRICS),
                        choices=sorted(METRICS),
                        help="Metrics to compute (default: all eleven)")
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_gen_images", type=int, default=0, help="0 means all")
    parser.add_argument("--max_ref_images", type=int, default=0, help="0 means all")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute rows already present in --output_csv")
    return parser.parse_args()


def main():
    args = parse_args()
    generations_dir = Path(args.generations_dir).expanduser().resolve()
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    output_csv = Path(args.output_csv).expanduser().resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    for label, path in (("generations", generations_dir), ("dataset", dataset_dir)):
        if not path.is_dir():
            raise SystemExit(f"{label} directory not found: {path}")

    runs = find_runs(generations_dir, args.methods, args.subjects)
    if not runs:
        raise SystemExit(f"No image runs found under {generations_dir}")

    done: set = set()
    existing = pd.DataFrame()
    if output_csv.exists() and not args.overwrite:
        existing = pd.read_csv(output_csv)
        done = set(zip(existing["method"], existing["subject"], existing["run"]))
        logger.info("Resuming: %d rows already in %s", len(done), output_csv)

    pending = [(m, s, d) for m, s, d in runs if (m, s, d.name) not in done]
    logger.info("%d runs total, %d to score", len(runs), len(pending))
    if not pending:
        return

    logger.info("Loading metrics: %s", ", ".join(args.metrics))
    metrics = {key: METRICS[key][1](args.device) for key in args.metrics}

    reference_cache: Dict[str, List[Image.Image]] = {}
    rows: List[dict] = []

    for index, (method, subject, prompt_dir) in enumerate(pending, start=1):
        if subject not in reference_cache:
            subject_dir = dataset_dir / subject
            reference_cache[subject] = (
                list_images(subject_dir, args.max_ref_images) if subject_dir.is_dir() else []
            )
            if not reference_cache[subject]:
                logger.warning("No reference images for subject %r under %s", subject, dataset_dir)
        references = reference_cache[subject]

        generated = list_images(prompt_dir, args.max_gen_images)
        if not generated:
            logger.warning("No images in %s; skipping", prompt_dir)
            continue

        prompt = read_prompt(prompt_dir)
        if not prompt:
            logger.warning("No prompt text in %s; prompt metrics will be NaN", prompt_dir)

        # CMMD's unbiased MMD estimator is undefined below two samples, and Vendi
        # is trivially 1.0 -- warn rather than let the diversity family quietly
        # turn into NaN. The paper's protocol generates four images per prompt.
        if len(generated) < 2 and {"cmmd", "vendi"} & set(args.metrics):
            logger.warning(
                "Only %d image in %s; the diversity metrics need at least 2 "
                "(the paper generates 4 per prompt)", len(generated), prompt_dir,
            )

        row = {
            "method": method,
            "subject": subject,
            "run": prompt_dir.name,
            "prompt": prompt,
            "num_gen_images": len(generated),
            "num_ref_images": len(references),
        }
        for key, metric in metrics.items():
            column = METRICS[key][0]
            try:
                row[column] = metric.evaluate(generated, references, prompts=[prompt] * len(generated))
            except Exception as exc:  # noqa: BLE001 - one metric must not sink the run
                logger.error("  %s failed on %s/%s/%s: %s", column, method, subject, prompt_dir.name, exc)
                row[column] = float("nan")

        rows.append(row)
        logger.info("[%d/%d] %s/%s/%s", index, len(pending), method, subject, prompt_dir.name)

        if len(rows) % 10 == 0:
            _flush(existing, rows, output_csv)

    _flush(existing, rows, output_csv)
    logger.info("Wrote %s", output_csv)


def _flush(existing: pd.DataFrame, rows: List[dict], path: Path) -> None:
    """Write accumulated rows, newest winning per ``(method, subject, run)``."""
    if not rows:
        return
    new_df = pd.DataFrame(rows)
    combined = pd.concat([existing, new_df], ignore_index=True) if not existing.empty else new_df
    combined = combined.drop_duplicates(subset=["method", "subject", "run"], keep="last")
    combined.to_csv(path, index=False)


if __name__ == "__main__":
    main()
