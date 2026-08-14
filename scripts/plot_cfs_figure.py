#!/usr/bin/env python3
"""Render the CFS qualitative figure (paper Figs. 3 and 4).

Puts a well-contained adapter next to a drifting one so the numbers in Tab. 7
become visible. Reads the probe images ``scripts/compute_cfs.py`` wrote under
``--cfs_dir`` and annotates each pair with its cosine drift or CFS_VQA score.

Layout, 3 rows x 4 columns::

    Row 1  cfs_class  [base | drifting_peft]  [base | contained_peft]
    Row 2  cfs_ext    [base | drifting_peft]  [base | contained_peft]
    Row 3  vqa_cfs    [drifting compose]      [contained compose]

Row 1 needs the optional ``class`` probe, which is not part of the published
CFS; without it that row renders as "missing" and rows 2-3 still work. Run
``compute_cfs.py --probes ext compose class`` if you want all three.

Usage::

    python scripts/plot_cfs_figure.py --output figures/fig_cfs_sdxl.pdf
    python scripts/plot_cfs_figure.py --backbone flux1_dev \\
        --overfit shira candle --healthy loha cat2 \\
        --output figures/fig_cfs_flux.pdf

Pick the two adapters from your own CFS CSV: ``--overfit`` should be a high
``cfs_ext`` row and ``--healthy`` a low one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import numpy as np

#: Fallback example pairs. Override with --overfit / --healthy using two rows
#: from your own CFS CSV -- a high cfs_ext row and a low one.
DEFAULTS = {
    "sdxl": {"overfit": ("shira", "candle"), "healthy": ("loha", "cat2")},
    "flux1_dev": {"overfit": ("shira", "candle"), "healthy": ("loha", "cat2")},
}


def _load(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def _read_json(path: Path) -> dict:
    """Read a probe's JSON sidecar, tolerating a missing or malformed file."""
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _drift_label(json_path: Path) -> str:
    d = _read_json(json_path)
    drift = d.get("drift")
    if drift is not None:
        return f"δ = {drift:.3f}"
    return ""


def _vqa_label(json_path: Path) -> str:
    """Label the compose panel, or say so when the VLM judge has not run yet."""
    data = _read_json(json_path)
    score = data.get("vqa_cfs")
    if score is not None:
        return f"CFS_VQA = {score:.2f}"
    if str(data.get("scoring_method", "")).startswith("pending"):
        return "not yet scored (run qwen3vl_compose_eval.py)"
    return ""


def make_figure(backbone: str, cfs_dir: Path, overfit: tuple, healthy: tuple,
                output: Path, dpi: int = 150):
    ov_method, ov_subj = overfit
    hl_method, hl_subj = healthy

    # ── Collect image arrays ──────────────────────────────────────────────────
    def probe_imgs(method, subj, probe):
        base  = cfs_dir / backbone / "_base"  / subj / f"{probe}.png"
        b_img = _load(base) if base.exists() else None
        peft_path = cfs_dir / backbone / method / subj / f"{probe}_peft.png"
        p_img = _load(peft_path) if peft_path.exists() else None
        json_path = cfs_dir / backbone / method / subj / f"{probe}.json"
        return b_img, p_img, json_path

    ov_class_base, ov_class_peft, ov_class_json = probe_imgs(ov_method, ov_subj, "cfs_class")
    ov_ext_base,   ov_ext_peft,   ov_ext_json   = probe_imgs(ov_method, ov_subj, "cfs_ext")
    hl_class_base, hl_class_peft, hl_class_json = probe_imgs(hl_method, hl_subj, "cfs_class")
    hl_ext_base,   hl_ext_peft,   hl_ext_json   = probe_imgs(hl_method, hl_subj, "cfs_ext")

    ov_compose_path = cfs_dir / backbone / ov_method / ov_subj / "cfs_compose.png"
    hl_compose_path = cfs_dir / backbone / hl_method / hl_subj / "cfs_compose.png"
    ov_compose_json = cfs_dir / backbone / ov_method / ov_subj / "cfs_compose.json"
    hl_compose_json = cfs_dir / backbone / hl_method / hl_subj / "cfs_compose.json"

    ov_compose = _load(ov_compose_path) if ov_compose_path.exists() else None
    hl_compose = _load(hl_compose_path) if hl_compose_path.exists() else None

    # ── Figure layout: 3 rows × 4 cols ───────────────────────────────────────
    # cols: [ov_base | ov_peft | hl_base | hl_peft]
    # row3 (compose): [ov_compose (span 2) | hl_compose (span 2)]
    fig = plt.figure(figsize=(14, 11))

    ROWS, COLS = 3, 4
    gs = fig.add_gridspec(ROWS, COLS,
                          hspace=0.35, wspace=0.05,
                          left=0.08, right=0.98,
                          top=0.92, bottom=0.04)

    def _imshow(ax, img, title="", xlabel="", border_color=None):
        if img is None:
            ax.text(0.5, 0.5, "missing", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="gray")
        else:
            ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        if title:
            ax.set_title(title, fontsize=8, pad=3)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=8, labelpad=3)
        if border_color:
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2.5)

    RED   = "#d62728"
    GREEN = "#2ca02c"
    GRAY  = "#7f7f7f"

    # ── Row 0: cfs_class ─────────────────────────────────────────────────────
    axes = [[fig.add_subplot(gs[r, c]) for c in range(COLS)] for r in range(ROWS)]

    ov_class_lbl = _drift_label(ov_class_json)
    hl_class_lbl = _drift_label(hl_class_json)

    _imshow(axes[0][0], ov_class_base,  title="base model",   border_color=GRAY)
    _imshow(axes[0][1], ov_class_peft,  title=f"{ov_method}/{ov_subj}",
            xlabel=ov_class_lbl, border_color=RED)
    _imshow(axes[0][2], hl_class_base,  title="base model",   border_color=GRAY)
    _imshow(axes[0][3], hl_class_peft,  title=f"{hl_method}/{hl_subj}",
            xlabel=hl_class_lbl, border_color=GREEN)

    # ── Row 1: cfs_ext ───────────────────────────────────────────────────────
    ov_ext_lbl = _drift_label(ov_ext_json)
    hl_ext_lbl = _drift_label(hl_ext_json)

    _imshow(axes[1][0], ov_ext_base,   title="base model",  border_color=GRAY)
    _imshow(axes[1][1], ov_ext_peft,   title=f"{ov_method}/{ov_subj}",
            xlabel=ov_ext_lbl, border_color=RED)
    _imshow(axes[1][2], hl_ext_base,   title="base model",  border_color=GRAY)
    _imshow(axes[1][3], hl_ext_peft,   title=f"{hl_method}/{hl_subj}",
            xlabel=hl_ext_lbl, border_color=GREEN)

    # ── Row 2: vqa_cfs / compose ─────────────────────────────────────────────
    # Merge cols 0-1 for overfit compose, cols 2-3 for healthy compose
    for ax in [axes[2][0], axes[2][1], axes[2][2], axes[2][3]]:
        ax.remove()

    ax_ov = fig.add_subplot(gs[2, 0:2])
    ax_hl = fig.add_subplot(gs[2, 2:4])

    ov_comp_lbl = _vqa_label(ov_compose_json)
    hl_comp_lbl = _vqa_label(hl_compose_json)

    _imshow(ax_ov, ov_compose,
            title=f"collapsed adapter: {ov_method}/{ov_subj}",
            xlabel=ov_comp_lbl, border_color=RED)
    _imshow(ax_hl, hl_compose,
            title=f"healthy adapter: {hl_method}/{hl_subj}",
            xlabel=hl_comp_lbl, border_color=GREEN)

    # ── Row labels (left margin) ──────────────────────────────────────────────
    row_labels = [
        r"$\mathbf{cfs_{class}}$" + "\nnear-class probe\n(trigger absent)",
        r"$\mathbf{cfs_{ext}}$"   + "\nfar-concept probe\n(trigger absent)",
        r"$\mathbf{vqa\_cfs}$"    + "\ncompose probe\n(trigger present)",
    ]
    for row_i, label in enumerate(row_labels):
        ax_ref = axes[row_i][0] if row_i < 2 else ax_ov
        x_pos = ax_ref.get_position().x0 - 0.065
        y_pos = ax_ref.get_position().y0 + ax_ref.get_position().height / 2
        fig.text(x_pos, y_pos, label, ha="center", va="center",
                 fontsize=8, rotation=90,
                 bbox=dict(boxstyle="round,pad=0.2", fc="whitesmoke", ec="none"))

    # ── Column group headers ──────────────────────────────────────────────────
    ov_x = (axes[0][0].get_position().x0 + axes[0][1].get_position().x1) / 2
    hl_x = (axes[0][2].get_position().x0 + axes[0][3].get_position().x1) / 2
    top_y = axes[0][0].get_position().y1 + 0.01

    fig.text(ov_x, top_y + 0.025, "Overfit adapter  (high CFS)",
             ha="center", va="bottom", fontsize=10, fontweight="bold", color=RED)
    fig.text(hl_x, top_y + 0.025, "Healthy adapter  (low CFS)",
             ha="center", va="bottom", fontsize=10, fontweight="bold", color=GREEN)

    # Vertical separator
    sep_x = (axes[0][1].get_position().x1 + axes[0][2].get_position().x0) / 2
    fig.add_artist(plt.Line2D([sep_x, sep_x], [0.02, 0.97],
                              transform=fig.transFigure,
                              color="lightgray", linewidth=1.2, linestyle="--"))

    # ── Legend patches ────────────────────────────────────────────────────────
    patches = [
        mpatches.Patch(color=GRAY,  label="Base model (no adapter)"),
        mpatches.Patch(color=RED,   label="Overfit adapter output"),
        mpatches.Patch(color=GREEN, label="Healthy adapter output"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.01), fontsize=8,
               frameon=True, framealpha=0.9)

    # ── Save ─────────────────────────────────────────────────────────────────
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone",  default="sdxl", choices=["sdxl", "flux1_dev"])
    p.add_argument("--cfs_dir",   default="cfs_generations")
    p.add_argument("--overfit",   nargs=2, metavar=("METHOD", "SUBJECT"), default=None,
                   help="Override overfit example, e.g. --overfit shira candle")
    p.add_argument("--healthy",   nargs=2, metavar=("METHOD", "SUBJECT"), default=None,
                   help="Override healthy example, e.g. --healthy loha cat2")
    p.add_argument("--output",    default="figures/fig_cfs.pdf")
    p.add_argument("--dpi",       type=int, default=150)
    return p.parse_args()


def main():
    args = parse_args()
    cfs_dir = Path(args.cfs_dir).expanduser().resolve()
    if not cfs_dir.is_dir():
        raise SystemExit(f"{cfs_dir} not found -- run scripts/compute_cfs.py first")

    defaults = DEFAULTS.get(args.backbone, DEFAULTS["sdxl"])
    overfit  = tuple(args.overfit) if args.overfit else defaults["overfit"]
    healthy  = tuple(args.healthy) if args.healthy else defaults["healthy"]

    output = Path(args.output).expanduser().resolve()

    make_figure(args.backbone, cfs_dir, overfit, healthy, output, dpi=args.dpi)


if __name__ == "__main__":
    main()
