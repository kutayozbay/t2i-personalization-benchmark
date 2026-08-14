#!/usr/bin/env python3
"""Turn a per-method metric table into the APEX ranking (paper Tab. 8).

Reads the CSV produced by ``scripts/aggregate_results.py``, computes the six
family scores, APEX, and -- for methods with cost signals -- the
efficiency-discounted APEX_E, and prints the ranking.

INPUT COLUMNS
-------------
One row per method. ``method`` plus any of the thirteen metric keys::

    dinov2  clip_i  clip_t  vqa  pickscore  imagereward  hpsv3
    styleloss  lpips  vendi  cmmd  cfs_ext  cfs_vqa

Optionally, the four cost signals of Eq. (4), which enable APEX_E::

    adapter_size_mb  train_seconds  backbone_params  gen_seconds

Values must be on the scale the paper reports: PickScore on its native cosine
scale, Style Loss scaled by 1e4. ``aggregate_results.py`` handles both.

TRAINING-FREE METHODS
---------------------
Inference-time adapters and image-to-image models do not modify weights, so CFS
is undefined for them (paper Sec. 4.2). Two ways to handle that:

- Leave ``cfs_ext``/``cfs_vqa`` empty. The stability family is dropped and the
  method is ranked on its five measured families. Honest, but its APEX is then
  not directly comparable with a PEFT method's.
- Pass ``--ideal-stability-for <method> ...`` to grant them the ideal stability
  term, reproducing the paper's Tab. 8. Those scores are upper bounds, and are
  flagged as such in the output.

USAGE
-----
    python scripts/compute_apex.py --input_csv results/per_method.csv

    python scripts/compute_apex.py \\
        --input_csv results/per_method.csv \\
        --ideal-stability-for ip_adapter qwen_image_edit_2511 \\
        --output_csv results/apex.csv --markdown results/apex.md
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.apex import (
    COST_SIGNALS,
    FAMILY_LABELS,
    IDEAL_STABILITY,
    REFERENCE_RANGES,
    compute_apex_table,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_COLUMNS = ["method", *FAMILY_LABELS, "apex", "cost", "apex_e"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute the APEX ranking from a per-method metric table.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Family keys: " + ", ".join(f"{k}={v}" for k, v in FAMILY_LABELS.items()),
    )
    parser.add_argument("--input_csv", required=True,
                        help="Per-method table from scripts/aggregate_results.py")
    parser.add_argument("--output_csv", default=None)
    parser.add_argument("--markdown", default=None,
                        help="Also write the ranking as a markdown table")
    parser.add_argument("--ideal-stability-for", nargs="*", default=[], dest="ideal_stability_for",
                        help="Methods to grant the ideal stability term (training-free methods). "
                             "Their APEX is an upper bound.")
    parser.add_argument("--sort_by", default="apex", choices=["apex", "apex_e", "method"])
    return parser.parse_args()


def main():
    args = parse_args()
    input_csv = Path(args.input_csv).expanduser().resolve()
    if not input_csv.exists():
        raise SystemExit(f"{input_csv} not found -- run scripts/aggregate_results.py first")

    df = pd.read_csv(input_csv)
    if "method" not in df.columns:
        raise SystemExit(f"{input_csv} has no 'method' column")

    known = set(REFERENCE_RANGES) | set(COST_SIGNALS) | {"method"}
    ignored = sorted(set(df.columns) - known)
    if ignored:
        logger.info("Ignoring non-metric columns: %s", ", ".join(ignored))

    missing = sorted(set(REFERENCE_RANGES) - set(df.columns))
    if missing:
        logger.warning("Absent metrics (their families are reduced or dropped): %s", ", ".join(missing))

    granted = set(args.ideal_stability_for)
    unknown = granted - set(df["method"])
    if unknown:
        raise SystemExit(
            f"--ideal-stability-for names methods not in {input_csv}: {', '.join(sorted(unknown))}"
        )

    rows = []
    for record in df.to_dict("records"):
        if record["method"] in granted:
            record = {**record, **IDEAL_STABILITY}
        rows.append(record)

    results = pd.DataFrame(compute_apex_table(rows))
    for column in OUTPUT_COLUMNS:
        if column not in results.columns:
            results[column] = float("nan")
    results = results[OUTPUT_COLUMNS]

    if args.sort_by == "method":
        results = results.sort_values("method")
    else:
        results = results.sort_values(args.sort_by, ascending=False, na_position="last")

    header = {**{k: k for k in ["method", "apex", "cost", "apex_e"]},
              **{k: f"{k} ({v})" for k, v in FAMILY_LABELS.items()}}
    printable = results.rename(columns=header)

    print()
    print(printable.to_string(index=False, na_rep="--", float_format=lambda v: f"{v:.3f}"))
    if granted:
        print(
            f"\nGranted the ideal stability term (APEX is an upper bound): "
            f"{', '.join(sorted(granted))}"
        )
    if results["apex_e"].isna().all():
        print("\nAPEX_E is blank: no cost signals in the input "
              f"({', '.join(COST_SIGNALS)}).")

    if args.output_csv:
        path = Path(args.output_csv).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(path, index=False)
        logger.info("Wrote %s", path)

    if args.markdown:
        path = Path(args.markdown).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(printable.to_markdown(index=False, floatfmt=".3f"))
        logger.info("Wrote %s", path)


if __name__ == "__main__":
    main()
