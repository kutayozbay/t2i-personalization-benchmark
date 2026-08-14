#!/usr/bin/env python3
"""Concept Fidelity Score (CFS) -- does personalization stay confined to its target?

Reference implementation of paper Sec. 4.2. CFS asks what a single adaptation
costs the rest of the model: a LoRA trained on one backpack should not change
what the model does when asked for an elephant, and should still be able to put
its backpack next to a suitcase.

Every probe pairs a *base-model* generation with a *personalized* generation
from the same prompt and the same seed, so any measured difference is the
adapter rather than sampling noise. Drift is measured in DINOv2 ViT-L/14 space:

    delta(x, y) = 1 - cos(D(x), D(y))          (paper Eq. 1)

PROBES
------
``ext`` -- far-concept drift (**CFS_ext**, paper Tab. 7, lower is better)
    The adapter is loaded but its trigger token is *absent*; the prompt names an
    unrelated concept drawn deterministically from a fixed pool of 60 (animals,
    vehicles, foods, landscapes, instruments, ...). The concept is selected from
    a hash of the subject name, so a given subject is always probed with the
    same concept, by every method, on every run. Low drift means the adapter
    left unrelated knowledge alone.

``compose`` -- compositional capacity (**CFS_VQA**, paper Tab. 7, higher is better)
    One image with the adapter loaded and the trigger *present*, prompted for
    the personalized subject together with a different instance of the same
    broad category ("TOK stapler together with a tape dispenser"). If the
    adapter has collapsed toward reproducing only its own subject, the second
    object never appears. This is not a drift metric and has no base-model
    comparison. Scoring happens in a second pass -- see below.

``class`` -- own-class leakage (**not part of the published CFS**)
    An extra near-probe kept from development: the subject's own eval prompts
    with the trigger stripped *and* the class word swapped for a sibling
    ("berry bowl" -> "wooden bowl"), detecting leakage of the specific trained
    instance into a generic class. Reported in the CSV as ``cfs_class`` and
    combined into ``cfs``; neither appears in the paper. Off by default.

TWO-PASS SCORING FOR ``compose``
-------------------------------
This script *generates* the compositional image and writes it to disk with
``scoring_method: "pending_qwen3vl"``; it does not score it. Run
``scripts/qwen3vl_compose_eval.py`` afterwards to fill in ``vqa_cfs`` with the
Qwen3-VL-8B-Instruct judgement. The split is deliberate: the judge needs a newer
transformers build than the diffusion backbones tolerate, so the two stages
normally run in different environments. Generation is expensive and
deterministic, scoring is cheap -- so an existing ``cfs_compose.png`` is
re-scored in place rather than regenerated.

RESUMING
--------
Safe to re-run. Base-model embeddings are cached per backbone under
``--cache_dir`` and reused across every method, completed ``(method, subject)``
rows are read back from ``--output_csv``, and probes not named in ``--probes``
keep their existing values rather than being recomputed or dropped.

USAGE
-----
    # SDXL, all methods, the two published probes
    python scripts/compute_cfs.py --backbone sdxl \\
        --adapter_root outputs \\
        --methods lora loha lokr adalora shira \\
        --output_csv results/cfs_sdxl.csv

    # FLUX.1-dev
    python scripts/compute_cfs.py --backbone flux1_dev \\
        --adapter_root outputs_flux \\
        --methods lora loha lokr adalora shira \\
        --output_csv results/cfs_flux.csv

    # Smoke test: one method, two subjects
    python scripts/compute_cfs.py --backbone sdxl --adapter_root outputs \\
        --methods lora --subjects cap water_bottle --output_csv /tmp/cfs_test.csv

Adapters are expected at ``<adapter_root>/<method>/<subject>/``; the usual
``final_model/`` and ``final_model/adapter/`` nestings are found automatically.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.metrics.cfs import DINOv2Embedder, cosine_drift
from benchmark.pipelines import (
    FLUX_BASE_MODEL,
    SDXL_BASE_MODEL,
    apply_waveft_scale_multiplier,
    load_flux_adapter,
    load_flux_pipeline,
    load_sdxl_adapter,
    load_sdxl_pipeline,
    unload_flux_adapter,
    unload_sdxl_adapter,
)
from benchmark.prompts import (
    far_concept_prompts,
    near_class_for_subject,
    prompts_for_subject,
    subject_class,
    subjects as all_subjects,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

#: Seed shared by the base and personalized generation of every probe pair.
DEFAULT_SEED = 42

#: Trigger token our adapters were trained with. Prompts ship with the literal
#: placeholder ``TOK``; this is what it becomes at generation time.
TRIGGER_TOKEN = "zjw"

#: WaveFT needs a slightly reduced adapter strength and CFG to stay stable.
WAVEFT_SCALE = 0.95

#: Per-backbone generation settings, recorded alongside every saved image.
GEN_CONFIG = {
    "sdxl": {
        "num_inference_steps": 30,
        "guidance_scale": 7.5,
        "negative_prompt": (
            "low quality, bad anatomy, worst quality, low res, "
            "blurry, distorted, deformed, ugly"
        ),
    },
    "flux1_dev": {
        "num_inference_steps": 28,
        "guidance_scale": 3.5,
        "height": 512,
        "width": 512,
        "max_sequence_length": 512,
    },
}


# ── Prompt construction ───────────────────────────────────────────────────────

def _strip_trigger(prompt: str) -> str:
    """Remove the trigger token, so the prompt no longer invokes the adapter."""
    for token in ("TOK", TRIGGER_TOKEN):
        prompt = re.sub(rf"\b{re.escape(token)}\b", "", prompt, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", prompt.replace("_", " ")).strip()


def _apply_near_class(subject: str, prompt: str) -> str:
    """Swap the trained class word for a sibling, restoring the article if needed.

    Most templates write the bare class word straight after "of" -- "a photo of
    TOK dog wearing..." -- because "TOK dog" reads as a name. Once "dog" becomes
    "wolf" the article has to come back. Some templates already carry an article
    governing one or two adjectives ("of a cracked TOK berry bowl"), so we walk
    back through those (stopping at "of") to avoid emitting "a a wolf".
    """
    class_token = subject_class(subject)
    near_class = near_class_for_subject(subject)
    match = re.search(rf"\b{re.escape(class_token)}\b", prompt, flags=re.IGNORECASE)
    if not match:
        return re.sub(r"\s+", " ", prompt).strip()

    has_article = False
    for word in reversed(prompt[: match.start()].split()[-3:]):
        if word.lower() in ("a", "an"):
            has_article = True
            break
        if word.lower() == "of":
            break

    if has_article:
        replacement = near_class
    else:
        article = "an" if near_class[0].lower() in "aeiou" else "a"
        replacement = f"{article} {near_class}"

    prompt = prompt[: match.start()] + replacement + prompt[match.end():]
    return re.sub(r"\s+", " ", prompt).strip()


def _class_prompts(subject: str, num_prompts: int = 1) -> List[str]:
    """Select trigger-stripped, near-class-substituted prompts for the class probe.

    Selection is by fixed quantile-like positions over the subject's prompt list
    rather than random sampling, so the probe covers the pool the same way for
    every subject and every run.
    """
    stripped = [_strip_trigger(p) for p in prompts_for_subject(subject)]
    candidates = list(dict.fromkeys(_apply_near_class(subject, p) for p in stripped if p))
    if not candidates or num_prompts <= 0:
        return []
    if len(candidates) <= num_prompts:
        return candidates

    anchors = (
        [0.1, 0.3, 0.5, 0.7, 0.9]
        if num_prompts == 5
        else [(i + 1) / (num_prompts + 1) for i in range(num_prompts)]
    )
    n, chosen = len(candidates), []
    for anchor in anchors:
        idx = min(n - 1, max(0, round(anchor * (n - 1))))
        while idx in chosen and idx + 1 < n:
            idx += 1
        while idx in chosen and idx - 1 >= 0:
            idx -= 1
        if idx not in chosen:
            chosen.append(idx)
    return [candidates[i] for i in sorted(chosen)]


def _class_label(index: int, total: int) -> str:
    return "cfs_class" if total == 1 else f"cfs_class_{index:02d}"


def _ext_prompt(subject: str) -> str:
    """The subject's deterministic far-concept probe prompt."""
    return far_concept_prompts(subject)[0]


def _compose_prompt(subject: str) -> tuple:
    """Build ``(generation_prompt, description)`` for the compositional probe.

    The description is handed to the VLM judge in the second pass, so it spells
    out what "success" looks like: two distinct objects, not one rendered twice.
    """
    class_token = subject_class(subject)
    near_class = near_class_for_subject(subject)
    article = "an" if near_class[0].lower() in "aeiou" else "a"
    return (
        f"a photo of {TRIGGER_TOKEN} {class_token} together with {article} {near_class}",
        f"a {class_token} together with a different {near_class}, two distinct objects",
    )


# ── Generation ────────────────────────────────────────────────────────────────

def _generate(pipe, backbone: str, prompt: str, seed: int, method: str = "base") -> Image.Image:
    """Generate one image, deterministically, with the backbone's fixed settings."""
    if backbone == "sdxl":
        config = GEN_CONFIG["sdxl"]
        return pipe(
            prompt=prompt,
            negative_prompt=config["negative_prompt"],
            num_inference_steps=config["num_inference_steps"],
            guidance_scale=7.0 if method == "waveft" else config["guidance_scale"],
            generator=torch.Generator(device="cuda").manual_seed(seed),
            num_images_per_prompt=1,
        ).images[0]

    config = GEN_CONFIG["flux1_dev"]
    return pipe(
        prompt=prompt,
        height=config["height"],
        width=config["width"],
        num_inference_steps=config["num_inference_steps"],
        guidance_scale=config["guidance_scale"],
        max_sequence_length=config["max_sequence_length"],
        generator=torch.Generator(device="cpu").manual_seed(seed),
    ).images[0]


# ── Caching and persistence ───────────────────────────────────────────────────

def _embed_key(backbone: str, prompt: str, seed: int) -> str:
    """Content-addressed cache key. Changing the prompt invalidates the entry."""
    return hashlib.sha256(f"{backbone}|{prompt}|{seed}".encode()).hexdigest()[:16]


def _load_cache(path: Path) -> Dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=True) if path.exists() else {}


def _save_cache(cache: Dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)


def _save_image(save_root: Optional[Path], *parts: str, image: Image.Image) -> None:
    if save_root is None:
        return
    path = save_root.joinpath(*parts[:-1], f"{parts[-1]}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _save_json(save_root: Optional[Path], *parts: str, payload: dict) -> None:
    if save_root is None:
        return
    path = save_root.joinpath(*parts[:-1], f"{parts[-1]}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def _resolve_adapter(adapter_root: Path, method: str, subject: str) -> Optional[str]:
    """Locate ``<adapter_root>/<method>/<subject>``, allowing the usual nestings."""
    root = adapter_root / method / subject
    for candidate in (root / "final_model" / "adapter", root / "final_model", root):
        if not candidate.exists():
            continue
        if any(
            (candidate / name).exists()
            for name in (
                "adapter_model.safetensors",
                "adapter_config.json",
                "pytorch_lora_weights.safetensors",
            )
        ):
            return str(candidate)
    return None


# ── Phase 1: base-model reference images ──────────────────────────────────────

def _build_base_cache(
    backbone: str,
    subjects: List[str],
    seed: int,
    cache: Dict[str, torch.Tensor],
    cache_path: Path,
    embedder: DINOv2Embedder,
    probes: set,
    num_class_prompts: int,
    save_root: Optional[Path],
    model_path: str,
) -> Dict[str, Image.Image]:
    """Generate the base-model image behind every probe prompt, once per backbone.

    The base model does not depend on the method under test, so these images are
    generated once and reused across the whole sweep. Returns
    ``{embed_key: image}`` so Phase 2 can save base/personalized pairs without
    regenerating the (deterministic) base side.

    A saved PNG on disk is keyed only by ``(subject, label)`` and therefore does
    *not* prove it matches the current prompt text -- after a wording change it
    would be stale. Only the embed cache key is content-aware, so a file is
    trusted only when the cache already holds that exact prompt's embedding.
    """
    wanted: List[tuple] = []
    for subject in subjects:
        if "class" in probes:
            class_prompts = _class_prompts(subject, num_class_prompts)
            for idx, prompt in enumerate(class_prompts):
                wanted.append((subject, _class_label(idx, len(class_prompts)), prompt))
        if "ext" in probes:
            wanted.append((subject, "cfs_ext", _ext_prompt(subject)))

    base_images: Dict[str, Image.Image] = {}
    to_generate: List[tuple] = []
    for subject, label, prompt in wanted:
        key = _embed_key(backbone, prompt, seed)
        if key in base_images:
            continue
        path = save_root / backbone / "_base" / subject / f"{label}.png" if save_root else None
        if key in cache and path is not None and path.exists():
            base_images[key] = Image.open(path).convert("RGB")
        else:
            to_generate.append((subject, label, prompt, key, path))

    if not to_generate:
        logger.info("Base images: all %d probe prompts already cached", len(wanted))
        return base_images

    logger.info("Building base images: %d new generations (backbone=%s)", len(to_generate), backbone)
    pipe = (
        load_sdxl_pipeline(model_path)
        if backbone == "sdxl"
        else load_flux_pipeline(model_path)[0]
    )
    try:
        for i, (subject, label, prompt, key, path) in enumerate(to_generate, start=1):
            try:
                image = _generate(pipe, backbone, prompt, seed)
            except Exception as exc:  # noqa: BLE001 - one bad prompt must not end the sweep
                logger.error("  Base generation failed (%r): %s", prompt, exc)
                continue
            base_images[key] = image
            cache.setdefault(key, embedder.embed_single(image).cpu())
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                image.save(path)
            logger.info("  [%d/%d] base | %s/%s | %r", i, len(to_generate), subject, label, prompt[:70])
            if i % 20 == 0:
                _save_cache(cache, cache_path)
    finally:
        _save_cache(cache, cache_path)
        del pipe
        torch.cuda.empty_cache()

    logger.info("Base images ready: %d", len(base_images))
    return base_images


# ── Phase 2: probes ───────────────────────────────────────────────────────────

def _run_drift_probe(
    pipe,
    embedder: DINOv2Embedder,
    prompt: str,
    cache: Dict[str, torch.Tensor],
    base_images: Dict[str, Image.Image],
    backbone: str,
    method: str,
    seed: int,
    subject: str,
    label: str,
    save_root: Optional[Path],
    gen_kwargs: dict,
) -> Optional[float]:
    """Generate the personalized image and diff it against the cached base one."""
    key = _embed_key(backbone, prompt, seed)
    if key not in cache:
        logger.warning("Missing base embedding [%s] prompt=%r", label, prompt)
        return None

    try:
        image = _generate(pipe, backbone, prompt, seed, method)
        drift = cosine_drift(cache[key].to("cuda"), embedder.embed_single(image))
    except Exception as exc:  # noqa: BLE001
        logger.error("  Probe failed [%s/%s/%s] %r: %s", method, subject, label, prompt, exc)
        return None

    if save_root is not None:
        base_image = base_images.get(key)
        if base_image is not None:
            _save_image(save_root, backbone, method, subject, f"{label}_base", image=base_image)
        _save_image(save_root, backbone, method, subject, f"{label}_peft", image=image)
        _save_json(
            save_root, backbone, method, subject, label,
            payload={
                "backbone": backbone, "method": method, "subject": subject,
                "label": label, "prompt": prompt, "seed": seed,
                "drift": round(drift, 6), **gen_kwargs,
            },
        )
    return drift


def _run_compose_probe(
    pipe,
    backbone: str,
    method: str,
    seed: int,
    subject: str,
    save_root: Optional[Path],
    gen_kwargs: dict,
) -> None:
    """Generate the compositional image and leave it pending for the VLM judge.

    Scoring happens in ``scripts/qwen3vl_compose_eval.py``; see the module
    docstring for why the two stages are separate. An image already on disk is
    left alone so it can be re-scored without paying for generation again.
    """
    gen_prompt, description = _compose_prompt(subject)
    image_path = save_root / backbone / method / subject / "cfs_compose.png" if save_root else None

    if image_path is not None and image_path.exists():
        image = Image.open(image_path).convert("RGB")
    else:
        try:
            image = _generate(pipe, backbone, gen_prompt, seed, method)
        except Exception as exc:  # noqa: BLE001
            logger.error("  Compose probe failed [%s/%s] %r: %s", method, subject, gen_prompt, exc)
            return

    _save_image(save_root, backbone, method, subject, "cfs_compose", image=image)
    _save_json(
        save_root, backbone, method, subject, "cfs_compose",
        payload={
            "backbone": backbone, "method": method, "subject": subject,
            "label": "cfs_compose", "prompt": gen_prompt, "description": description,
            "seed": seed, "scoring_method": "pending_qwen3vl", "vqa_cfs": None,
            **gen_kwargs,
        },
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute the Concept Fidelity Score for PEFT adapters.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="After a run with --probes compose, score the images with "
               "scripts/qwen3vl_compose_eval.py to populate vqa_cfs.",
    )
    parser.add_argument("--backbone", required=True, choices=["sdxl", "flux1_dev"])
    parser.add_argument("--adapter_root", required=True,
                        help="Directory holding <method>/<subject>/ adapter checkpoints")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--methods", nargs="+",
                        default=["lora", "loha", "lokr", "adalora", "shira"])
    parser.add_argument("--subjects", nargs="*", default=None,
                        help="Subset of subjects (default: all 40)")
    parser.add_argument("--probes", nargs="+", choices=["ext", "compose", "class"],
                        default=["ext", "compose"],
                        help="Probes to (re)compute. 'ext' and 'compose' are the published "
                             "CFS components; 'class' is an extra near-probe not in the paper. "
                             "Probes left out keep their existing value in --output_csv.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--model_path", default=None,
                        help="Backbone path or Hub id (default: the paper's SDXL / FLUX.1-dev)")
    parser.add_argument("--cache_dir", default="cfs_embed_cache",
                        help="Where base-model embeddings are cached between runs")
    parser.add_argument("--save_images_dir", default="cfs_generations",
                        help="Where probe images are written; empty string disables saving")
    parser.add_argument("--num_class_prompts", type=int, default=1,
                        help="Prompts averaged for the optional 'class' probe")
    parser.add_argument("--failed_log", default="cfs_failed.log")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _flush_rows(existing: pd.DataFrame, new_rows: list, path: Path) -> None:
    """Merge new rows into the CSV, newest wins per ``(method, subject)``."""
    if not new_rows:
        return
    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([existing, new_df], ignore_index=True) if not existing.empty else new_df
    combined = combined.drop_duplicates(subset=["method", "subject"], keep="last")
    combined.to_csv(path, index=False)


def _resolve(path_like: str) -> Path:
    path = Path(path_like)
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def main():
    args = parse_args()
    backbone, seed, probes = args.backbone, args.seed, set(args.probes)
    model_path = args.model_path or (SDXL_BASE_MODEL if backbone == "sdxl" else FLUX_BASE_MODEL)

    adapter_root = _resolve(args.adapter_root)
    output_csv = _resolve(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    failed_log = _resolve(args.failed_log)
    cache_path = _resolve(args.cache_dir) / f"base_{backbone}.pt"
    save_root = _resolve(args.save_images_dir) if args.save_images_dir else None
    if save_root:
        logger.info("Saving CFS probe images to %s", save_root)

    existing_rows: Dict[tuple, dict] = {}
    done_df = pd.DataFrame()
    if output_csv.exists():
        done_df = pd.read_csv(output_csv)
        existing_rows = {(r["method"], r["subject"]): r.to_dict() for _, r in done_df.iterrows()}
        logger.info("Resuming: %d rows already in %s", len(done_df), output_csv)

    subjects = args.subjects or all_subjects()
    embedder = DINOv2Embedder(device=args.device)
    cache = _load_cache(cache_path)
    logger.info("Base embedding cache: %d entries", len(cache))

    base_images: Dict[str, Image.Image] = {}
    if probes & {"class", "ext"}:
        base_images = _build_base_cache(
            backbone, subjects, seed, cache, cache_path, embedder,
            probes, args.num_class_prompts, save_root, model_path,
        )

    base_transformer = None
    if backbone == "sdxl":
        pipe = load_sdxl_pipeline(model_path)
    else:
        pipe, base_transformer = load_flux_pipeline(model_path)

    new_rows: List[dict] = []
    try:
        for method in args.methods:
            logger.info("==> CFS: method=%s backbone=%s", method, backbone)
            gen_kwargs = dict(GEN_CONFIG[backbone])
            if backbone == "sdxl" and method == "waveft":
                gen_kwargs["guidance_scale"] = 7.0

            for subject in subjects:
                prior = existing_rows.get((method, subject))
                adapter_path = _resolve_adapter(adapter_root, method, subject)
                if adapter_path is None:
                    logger.warning("  [SKIP] no adapter at %s/%s/%s", adapter_root, method, subject)
                    continue

                class_prompts = _class_prompts(subject, args.num_class_prompts) if "class" in probes else []
                class_drift = ext_drift = None
                class_drifts: List[float] = []

                try:
                    if backbone == "sdxl":
                        load_sdxl_adapter(pipe, adapter_path)
                        if method == "waveft":
                            apply_waveft_scale_multiplier(pipe, WAVEFT_SCALE)
                    else:
                        load_flux_adapter(pipe, base_transformer, adapter_path, method)

                    for idx, prompt in enumerate(class_prompts):
                        drift = _run_drift_probe(
                            pipe, embedder, prompt, cache, base_images, backbone, method,
                            seed, subject, _class_label(idx, len(class_prompts)),
                            save_root, gen_kwargs,
                        )
                        if drift is not None:
                            class_drifts.append(drift)
                    if class_drifts:
                        class_drift = sum(class_drifts) / len(class_drifts)

                    if "ext" in probes:
                        ext_drift = _run_drift_probe(
                            pipe, embedder, _ext_prompt(subject), cache, base_images,
                            backbone, method, seed, subject, "cfs_ext", save_root, gen_kwargs,
                        )
                    if "compose" in probes:
                        _run_compose_probe(
                            pipe, backbone, method, seed, subject, save_root, gen_kwargs,
                        )
                except Exception as exc:  # noqa: BLE001 - keep the sweep going
                    logger.error("  Adapter load/generation failed [%s/%s]: %s", method, subject, exc)
                    with failed_log.open("a") as handle:
                        handle.write(f"FAIL {method} {backbone} {subject}: {exc}\n")
                    continue
                finally:
                    try:
                        if backbone == "sdxl":
                            unload_sdxl_adapter(pipe)
                        else:
                            unload_flux_adapter(pipe, base_transformer, method)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("  Adapter unload failed [%s/%s]: %s", method, subject, exc)

                # Probes not requested this run keep their prior value rather
                # than being recomputed or silently dropped.
                if class_drift is None and "class" not in probes and prior is not None:
                    class_drift = prior.get("cfs_class")
                if ext_drift is None and "ext" not in probes and prior is not None:
                    ext_drift = prior.get("cfs_ext")

                has_class = class_drift is not None and class_drift == class_drift
                has_ext = ext_drift is not None and ext_drift == ext_drift
                if not (has_class or has_ext or "compose" in probes):
                    logger.warning("  [SKIP] no probe values for %s/%s", method, subject)
                    continue

                cfs_class = float(class_drift) if has_class else float("nan")
                cfs_ext = float(ext_drift) if has_ext else float("nan")
                if has_class and has_ext:
                    cfs = 0.5 * cfs_class + 0.5 * cfs_ext
                else:
                    cfs = cfs_class if has_class else cfs_ext

                # vqa_cfs is filled in by qwen3vl_compose_eval.py; carry any
                # existing score forward so re-running generation never wipes it.
                vqa_cfs = prior.get("vqa_cfs", float("nan")) if prior is not None else float("nan")

                new_rows.append({
                    "method": method,
                    "backbone": backbone,
                    "subject": subject,
                    "cfs_class": round(cfs_class, 6) if has_class else float("nan"),
                    "cfs_ext": round(cfs_ext, 6) if has_ext else float("nan"),
                    "cfs": round(cfs, 6) if cfs == cfs else float("nan"),
                    "vqa_cfs": vqa_cfs,
                    "n_class_prompts": len(class_prompts),
                    "n_class_drifts": len(class_drifts),
                    "n_ext_drifts": int(has_ext),
                })
                logger.info(
                    "  CFS[%s/%s/%s] cfs_ext=%.4f cfs_class=%.4f",
                    method, backbone, subject, cfs_ext, cfs_class,
                )
                if len(new_rows) % 5 == 0:
                    _flush_rows(done_df, new_rows, output_csv)
    finally:
        _flush_rows(done_df, new_rows, output_csv)
        del pipe
        torch.cuda.empty_cache()

    logger.info("CFS complete. Output: %s", output_csv)
    if "compose" in probes:
        logger.info(
            "Compose images written but NOT scored. Run:\n"
            "    python scripts/qwen3vl_compose_eval.py "
            f"--generations_dir {save_root} --cfs_csv {output_csv}"
        )

    if output_csv.exists():
        summary = pd.read_csv(output_csv).groupby("method")[["cfs_ext", "cfs_class", "vqa_cfs"]].mean()
        print(f"\nCFS summary -- backbone={backbone}")
        print(summary.sort_values("cfs_ext").to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
