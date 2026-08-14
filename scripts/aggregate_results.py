#!/usr/bin/env python3
"""Collapse per-subject metric rows into the per-method table APEX consumes.

``run_metrics.py`` and ``compute_cfs.py`` both write one row per
(method, subject, ...). This script averages them over subjects, joins the two
sources on ``method``, renames the columns to the keys ``benchmark.apex``
expects, and applies the two unit conventions the paper reports in:

- **PickScore** is divided by 100 onto its native cosine scale (Tab. 5).
- **Style Loss** is multiplied by 1e4 (Tab. 6), matching the fixed reference
  range in ``benchmark.apex.REFERENCE_RANGES``.

Getting either of those wrong silently shifts APEX, so both are done here rather
than being left to the caller.

USAGE
-----
    python scripts/aggregate_results.py \\
        --metrics_csv results/metrics.csv \\
        --cfs_csv results/cfs_sdxl.csv results/cfs_flux.csv \\
        --output_csv results/per_method.csv

The output is what ``scripts/compute_apex.py`` reads.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

#: run_metrics.py column -> benchmark.apex metric key.
METRIC_COLUMNS = {
    "DINOv2": "dinov2",
    "CLIP-I": "clip_i",
    "CLIP-T": "clip_t",
    "VQA": "vqa",
    "PickScore": "pickscore",
    "ImageReward": "imagereward",
    "HPSv3": "hpsv3",
    "Style Loss": "styleloss",
    "LPIPS": "lpips",
    "Vendi Score": "vendi",
    "CMMD": "cmmd",
}

#: compute_cfs.py column -> benchmark.apex metric key.
CFS_COLUMNS = {"cfs_ext": "cfs_ext", "vqa_cfs": "cfs_vqa"}

#: Unit conversions applied after averaging, so the values match the paper's
#: tables and the fixed APEX reference ranges.
UNIT_SCALES = {
    "pickscore": 1 / 100,   # reported on the native cosine scale
    "styleloss": 1e4,       # reported scaled by 1e4
}


def _mean_by_method(df: pd.DataFrame, columns: dict, source: str) -> pd.DataFrame:
    """Average the mapped columns over subjects, one row per method."""
    if "method" not in df.columns:
        raise SystemExit(f"{source} has no 'method' column")

    present = {src: dst for src, dst in columns.items() if src in df.columns}
    missing = sorted(set(columns) - set(present))
    if missing:
        logger.warning("%s is missing columns: %s", source, ", ".join(missing))
    if not present:
        raise SystemExit(f"{source} has none of the expected metric columns")

    numeric = df[["method", *present]].copy()
    for column in present:
        numeric[column] = pd.to_numeric(numeric[column], errors="coerce")

    grouped = numeric.groupby("method", as_index=False).mean(numeric_only=True)
    return grouped.rename(columns=present)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Average per-subject metrics into a per-method table.",
    )
    parser.add_argument("--metrics_csv", nargs="+", required=True,
                        help="One or more CSVs from run_metrics.py")
    parser.add_argument("--cfs_csv", nargs="*", default=[],
                        help="One or more CSVs from compute_cfs.py (optional)")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--subjects", nargs="*", default=None,
                        help="Restrict the average to these subjects")
    parser.add_argument("--exclude_subjects", nargs="*", default=None)
    return parser.parse_args()


def _read_all(paths: List[str], subjects, exclude) -> pd.DataFrame:
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        if subjects:
            df = df[df["subject"].isin(subjects)]
        if exclude:
            df = df[~df["subject"].isin(exclude)]
        logger.info("%s: %d rows, %d subjects", path, len(df), df["subject"].nunique())
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main():
    args = parse_args()

    metrics = _read_all(args.metrics_csv, args.subjects, args.exclude_subjects)
    table = _mean_by_method(metrics, METRIC_COLUMNS, "metrics CSV")

    if args.cfs_csv:
        cfs = _read_all(args.cfs_csv, args.subjects, args.exclude_subjects)
        cfs_table = _mean_by_method(cfs, CFS_COLUMNS, "CFS CSV")
        table = table.merge(cfs_table, on="method", how="outer")
    else:
        logger.info("No --cfs_csv given; the stability family will be absent from APEX")

    for column, scale in UNIT_SCALES.items():
        if column in table.columns:
            table[column] = table[column] * scale

    output_csv = Path(args.output_csv).expanduser().resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)

    logger.info("Wrote %s (%d methods)", output_csv, len(table))
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
