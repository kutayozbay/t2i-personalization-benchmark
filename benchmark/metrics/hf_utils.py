from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import torch


def _extract_feature_tensor(out):
    """Return the projected embedding tensor from a CLIP feature call.

    transformers <5 returned a raw Tensor from ``get_image_features`` /
    ``get_text_features``; transformers >=5 returns a
    ``BaseModelOutputWithPooling`` whose ``pooler_output`` holds the projected
    embedding. This normalizes both so downstream ``.norm()`` calls keep working.
    """
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        tensor = getattr(out, attr, None)
        if tensor is not None:
            return tensor
    last_hidden = getattr(out, "last_hidden_state", None)
    if last_hidden is not None:
        return last_hidden[:, 0, :]
    raise AttributeError(
        f"Cannot extract a feature tensor from {type(out).__name__}"
    )


def clip_image_features(model, **inputs):
    """Version-portable ``model.get_image_features`` returning a Tensor."""
    return _extract_feature_tensor(model.get_image_features(**inputs))


def clip_text_features(model, **inputs):
    """Version-portable ``model.get_text_features`` returning a Tensor."""
    return _extract_feature_tensor(model.get_text_features(**inputs))


def is_hf_offline() -> bool:
    flag = os.getenv("HF_HUB_OFFLINE", "").strip().lower()
    return flag not in {"", "0", "false", "no"}


def resolve_model_source(model_id: str, offline: bool) -> str:
    """
    Resolve a Hugging Face model source.

    - Online mode: return repo id unchanged.
    - Offline mode: return local snapshot path from cache when available.

    This avoids resolver issues when repo-id loading in strict offline mode fails.
    """
    if not offline:
        return model_id

    hub_cache_env = os.getenv("HF_HUB_CACHE")
    if hub_cache_env:
        hub_cache = Path(hub_cache_env).expanduser()
    else:
        hf_home = Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser()
        hub_cache = hf_home / "hub"

    repo_dir = hub_cache / f"models--{model_id.replace('/', '--')}"
    refs_main = repo_dir / "refs" / "main"
    if refs_main.exists():
        rev = refs_main.read_text(encoding="utf-8").strip()
        snap = repo_dir / "snapshots" / rev
        if snap.exists():
            return str(snap)
    return model_id


def load_model_with_safetensor_fallback(
    model_cls,
    model_id: str,
    *,
    offline: bool,
    logger: logging.Logger | None = None,
    **kwargs: Any,
):
    """
    Load a HF model and gracefully fall back to non-safetensor weights.

    Some older model repos, including CLIP checkpoints commonly used in this
    project, only ship `pytorch_model.bin`. When callers force
    `use_safetensors=True`, Transformers raises during initialization. We first
    try the preferred safetensor path, then retry with `use_safetensors=False`.
    """
    source = resolve_model_source(model_id, offline=offline)
    errors = []
    requested_safetensors = kwargs.pop("use_safetensors", None)

    if requested_safetensors is True:
        attempts = [True, False]
    elif requested_safetensors is False:
        attempts = [False]
    else:
        attempts = [None]

    for use_safetensors in attempts:
        load_kwargs = dict(kwargs)
        load_kwargs["local_files_only"] = offline
        if use_safetensors is not None:
            load_kwargs["use_safetensors"] = use_safetensors
        try:
            model = model_cls.from_pretrained(source, **load_kwargs)
            if requested_safetensors is True and use_safetensors is False and logger is not None:
                logger.warning(
                    "Falling back to non-safetensors weights for %s because no safetensor checkpoint was found.",
                    model_id,
                )
            return model
        except Exception as exc:  # noqa: BLE001
            errors.append((use_safetensors, exc))

    detail = "; ".join(
        f"use_safetensors={use_safetensors}: {exc}"
        for use_safetensors, exc in errors
    )
    raise RuntimeError(f"Failed to load {model_id}. Attempts: {detail}")
