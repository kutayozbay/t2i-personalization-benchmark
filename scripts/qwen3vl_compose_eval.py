#!/usr/bin/env python3
"""Score the CFS compositional probe with Qwen3-VL -- the CFS_VQA half of CFS.

``scripts/compute_cfs.py`` generates one image per (method, subject) showing the
personalized subject together with a different instance of the same broad
category, and marks it ``scoring_method: "pending_qwen3vl"``. This script finds
those images, asks Qwen3-VL-8B-Instruct whether *both* requested objects are
actually present as separate things, and writes the verdict back into both the
per-image JSON and the ``vqa_cfs`` column of the CFS CSV.

The five-level scale of paper Sec. 4.2, from complete failure (only one of them,
or neither, is present) to full compliance (both appear clearly as separate
objects), maps to::

    definitely_no  probably_no  unclear  probably_yes  definitely_yes
        0.1            0.3        0.5        0.7            0.9

A VLM judge is used because the cheaper alternatives were not trustworthy here:
a generic VQA model (ViLT) and an open-vocabulary detector (OWL-ViT) were both
tried, and OWL-ViT reported "yes, two distinct objects" for images containing
only one. An unparseable answer falls back to ``unclear`` (0.5) rather than
being counted as either success or failure.

SEPARATE ENVIRONMENT
--------------------
Qwen3-VL needs a newer transformers than the diffusion backbones tolerate, which
is why this is a second pass rather than part of ``compute_cfs.py``::

    conda create -n qwen3vl python=3.11 -y
    conda activate qwen3vl
    pip install torch --index-url https://download.pytorch.org/whl/cu128
    pip install git+https://github.com/huggingface/transformers
    pip install accelerate pillow pandas

USAGE
-----
    python scripts/qwen3vl_compose_eval.py \\
        --cfs_generations_dir cfs_generations \\
        --backbone sdxl \\
        --output_csv results/cfs_sdxl.csv

Safe to re-run: already-scored rows are skipped unless ``--rescore_existing`` is
passed, and progress is flushed to the CSV every few rows so a GPU failure
partway through does not discard completed work.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

#: The five-level compliance scale of paper Sec. 4.2.
VERDICT_SCORES = {
    "definitely_no": 0.1,
    "probably_no": 0.3,
    "unclear": 0.5,
    "probably_yes": 0.7,
    "definitely_yes": 0.9,
}

#: Marker written by compute_cfs.py for images awaiting judgement.
PENDING = "pending_qwen3vl"

#: Marker written here once an image has been scored.
SCORED = "qwen3vl_direct"


def build_question(description: str) -> str:
    """Ask about *this* image's specific pairing, with the scale spelled out.

    ``description`` comes from the JSON compute_cfs.py wrote, e.g. "a stapler
    together with a different tape dispenser, two distinct objects", so the
    judge is asked about the concrete pair rather than a generic notion of
    compositionality. Requesting ``objects_seen`` before ``verdict`` makes the
    model commit to what it sees first, and leaves an auditable trace.
    """
    return (
        f"Look closely at this image. We want to know whether it clearly shows {description}. "
        "Use this 5-level scale: definitely_no, probably_no, unclear, probably_yes, definitely_yes. "
        "Answer in exactly this format:\n"
        "objects_seen: <brief description of what you actually see>\n"
        "verdict: <definitely_no/probably_no/unclear/probably_yes/definitely_yes>"
    )


def normalize_verdict(raw: Optional[str]) -> str:
    """Map a raw verdict string onto the five-level scale, defaulting to ``unclear``."""
    if not raw:
        return "unclear"
    verdict = raw.strip().lower().replace(" ", "_").replace("-", "_")
    verdict = {"yes": "definitely_yes", "no": "definitely_no"}.get(verdict, verdict)
    return verdict if verdict in VERDICT_SCORES else "unclear"


def parse_response(text: str) -> str:
    """Extract the verdict from the model's reply.

    Anything unparseable becomes ``unclear`` (0.5) rather than being scored as a
    success or a failure, so a malformed reply cannot bias a method's CFS_VQA in
    either direction.
    """
    match = re.search(
        r"verdict:\s*(definitely_no|probably_no|unclear|probably_yes|definitely_yes|yes|no)",
        text,
        re.IGNORECASE,
    )
    return normalize_verdict(match.group(1) if match else None)


def find_pending(cfs_dir: Path, backbone: str, rescore_existing: bool = False) -> List[Path]:
    """Collect ``cfs_compose.json`` files awaiting (or due for re-)scoring.

    Layout: ``<cfs_dir>/<backbone>/<method>/<subject>/cfs_compose.json``.
    """
    found = []
    for json_path in sorted((cfs_dir / backbone).glob("*/*/cfs_compose.json")):
        try:
            scoring_method = str(json.loads(json_path.read_text()).get("scoring_method", ""))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable %s: %s", json_path, exc)
            continue
        if scoring_method.startswith(PENDING) or (rescore_existing and scoring_method == SCORED):
            found.append(json_path)
    return found


def _is_cudnn_init_error(exc: Exception) -> bool:
    message = str(exc)
    return "CUDNN_STATUS_NOT_INITIALIZED" in message or "cuDNN error" in message


def ask_qwen(model, processor, image: Image.Image, question: str) -> str:
    """Put one image and question to the model and return its raw reply."""
    messages = [{
        "role": "user",
        "content": [{"type": "image", "image": image}, {"type": "text", "text": question}],
    }]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)

    try:
        generated = model.generate(**inputs, max_new_tokens=64)
    except RuntimeError as exc:
        if not _is_cudnn_init_error(exc):
            raise
        # Seen on mixed CUDA runtimes; disabling cuDNN costs speed, not correctness.
        logger.warning("cuDNN init failure; retrying this sample with cuDNN disabled")
        torch.cuda.empty_cache()
        torch.backends.cudnn.enabled = False
        generated = model.generate(**inputs, max_new_tokens=64)

    trimmed = generated[0][inputs["input_ids"].shape[1]:]
    return processor.decode(trimmed, skip_special_tokens=True).strip()


def flush_scores(output_csv: Path, scores: Dict[Tuple[str, str], float]) -> None:
    """Patch ``vqa_cfs`` into the CFS CSV.

    The CSV is re-read immediately before writing, so rows added by a
    concurrently running ``compute_cfs.py`` are preserved rather than clobbered
    by a stale in-memory copy.
    """
    if not scores:
        return
    df = pd.read_csv(output_csv)
    for (method, subject), score in scores.items():
        mask = (df["method"] == method) & (df["subject"] == subject)
        if not mask.any():
            logger.warning("No row for %s/%s in %s; score dropped", method, subject, output_csv)
            continue
        df.loc[mask, "vqa_cfs"] = score
    df.to_csv(output_csv, index=False)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Score CFS compositional probes with Qwen3-VL-8B-Instruct.",
    )
    parser.add_argument("--cfs_generations_dir", default="cfs_generations",
                        help="Directory compute_cfs.py wrote probe images to")
    parser.add_argument("--backbone", required=True, choices=["sdxl", "flux1_dev"])
    parser.add_argument("--output_csv", required=True,
                        help="CFS CSV whose vqa_cfs column is patched in place")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="Only score these methods (default: everything pending)")
    parser.add_argument("--rescore_existing", action="store_true",
                        help="Also re-judge rows already scored by this script")
    return parser.parse_args()


def main():
    args = parse_args()
    output_csv = Path(args.output_csv)
    if not output_csv.exists():
        raise SystemExit(f"{output_csv} not found -- run scripts/compute_cfs.py first")

    json_paths = find_pending(Path(args.cfs_generations_dir), args.backbone, args.rescore_existing)
    if args.methods:
        allowed = set(args.methods)
        json_paths = [p for p in json_paths if p.parent.parent.name in allowed]

    mode = "pending + already-scored" if args.rescore_existing else "pending"
    logger.info("Found %d %s compose images", len(json_paths), mode)
    if not json_paths:
        return

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    logger.info("Loading %s", MODEL_ID)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype="auto", device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    scores: Dict[Tuple[str, str], float] = {}
    for index, json_path in enumerate(json_paths, start=1):
        data = json.loads(json_path.read_text())
        image = Image.open(json_path.parent / "cfs_compose.png").convert("RGB")

        response = ask_qwen(model, processor, image, build_question(data.get("description", "")))
        verdict = parse_response(response)
        score = VERDICT_SCORES[verdict]

        data.update({
            "scoring_method": SCORED,
            "vlm_verdict": verdict,
            "vlm_raw_response": response,
            "vqa_cfs": score,
        })
        json_path.write_text(json.dumps(data, indent=2))
        scores[(data["method"], data["subject"])] = score

        logger.info(
            "  [%d/%d] %s/%s -> %s (%.1f) | %r",
            index, len(json_paths), data["method"], data["subject"], verdict, score, response,
        )
        if index % 5 == 0:
            flush_scores(output_csv, scores)

    flush_scores(output_csv, scores)
    logger.info("Patched %d rows into %s", len(scores), output_csv)


if __name__ == "__main__":
    main()
