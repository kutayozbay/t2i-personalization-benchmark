"""Backbone loading and PEFT-adapter attachment for the CFS probes.

CFS is the one metric that has to *generate* images rather than score existing
ones: it compares what the base model produces against what the personalized
model produces from the same prompt and seed (paper Sec. 4.2). This module is
the minimum needed for that -- load a backbone, attach an adapter, detach it
again -- and deliberately nothing more. Producing the benchmark's evaluation
images is out of scope for this repository; see the README.

Two backbones are supported, matching the paper:

- **SDXL** (``stabilityai/stable-diffusion-xl-base-1.0``), adapter on the UNet.
- **FLUX.1-dev** (``black-forest-labs/FLUX.1-dev``), adapter on the transformer.

Adapters are loaded through PEFT, except for legacy LoRA checkpoints saved as
``pytorch_lora_weights.safetensors``, which go through the diffusers loader.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "FLUX_BASE_MODEL",
    "SDXL_BASE_MODEL",
    "apply_waveft_scale_multiplier",
    "load_flux_adapter",
    "load_flux_pipeline",
    "load_sdxl_adapter",
    "load_sdxl_pipeline",
    "resolve_adapter_dir",
    "unload_flux_adapter",
    "unload_sdxl_adapter",
]

#: Default backbone identifiers. Any local path or Hub id works too.
SDXL_BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
FLUX_BASE_MODEL = "black-forest-labs/FLUX.1-dev"

#: Adapter types loaded with the pip-installed PEFT package.
_PEFT_TYPES_INSTALLED = {"LORA", "ADALORA", "LOHA", "LOKR", "VERA", "SHIRA"}

#: Adapter types needing a local PEFT fork (WaveFT lives in Sparse_PEFT).
_PEFT_TYPES_LOCAL = {"WAVEFT", "FOURIERFT", "DELORA", "CURVEFT"}


# ── Adapter discovery ─────────────────────────────────────────────────────────

def resolve_adapter_dir(adapter_path: str | Path) -> str:
    """Find the directory actually holding the adapter weights.

    Training runs nest the checkpoint differently depending on the trainer, so
    ``adapter_path`` itself, ``<path>/final_model`` and ``<path>/adapter`` are
    all tried, in that order. Returns ``adapter_path`` unchanged if none of them
    contains a recognisable checkpoint, so the caller's loader raises the error
    with the path the user actually typed.
    """
    base = Path(adapter_path).expanduser().resolve()
    weight_files = (
        "adapter_model.safetensors",
        "adapter_model.bin",
        "adapter_config.json",
        "pytorch_lora_weights.safetensors",
    )
    for candidate in (base, base / "final_model", base / "adapter"):
        if candidate.exists() and any((candidate / f).exists() for f in weight_files):
            return str(candidate)
    return str(base)


def _read_peft_type(adapter_dir: str | Path) -> Optional[str]:
    """Read ``peft_type`` out of ``adapter_config.json``, or None if unreadable."""
    config_path = Path(adapter_dir) / "adapter_config.json"
    if not config_path.exists():
        return None
    try:
        with config_path.open(encoding="utf-8") as handle:
            peft_type = json.load(handle).get("peft_type")
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read %s: %s", config_path, exc)
        return None
    return peft_type.upper() if isinstance(peft_type, str) else None


def _ensure_peft_source(peft_source_dir: str | None, peft_type: str | None) -> None:
    """Put a local PEFT fork on ``sys.path`` when the adapter type needs one.

    WaveFT and friends are not in upstream PEFT; they need the Sparse_PEFT fork.
    Everything else uses the installed package.
    """
    import sys

    if peft_source_dir and peft_source_dir.strip().lower() in {
        "installed", "none", "null", "pip", "site-packages",
    }:
        return

    if peft_source_dir:
        candidate = Path(peft_source_dir).expanduser().resolve()
    else:
        peft_type = (peft_type or "").upper()
        if peft_type not in _PEFT_TYPES_LOCAL:
            return  # installed PEFT handles it
        candidate = (Path.home() / "Sparse_PEFT").resolve()

    if not candidate.is_dir():
        logger.warning(
            "PEFT source %s not found; falling back to the installed package. "
            "Adapter types %s need the Sparse_PEFT fork.",
            candidate, ", ".join(sorted(_PEFT_TYPES_LOCAL)),
        )
        return

    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
    loaded = sys.modules.get("peft")
    if loaded is not None and str(candidate) not in str(Path(getattr(loaded, "__file__", "")).resolve()):
        logger.warning("Reloading peft from local source: %s", candidate)
        for name in [k for k in sys.modules if k == "peft" or k.startswith("peft.")]:
            del sys.modules[name]
    logger.info("Using local PEFT source: %s", candidate)


# ── SDXL ──────────────────────────────────────────────────────────────────────

def load_sdxl_pipeline(
    model_path: str = SDXL_BASE_MODEL,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    """Load an SDXL pipeline with the progress bar off and TF32 enabled.

    Local SDXL snapshots frequently ship only the ``fp16`` variant files, so
    both variants are tried before giving up.

    Note on dtype: with ``torch.float16`` the VAE is upcast to fp32, because
    fp16 VAE decoding produces severe colour artifacts in SDXL. ``bfloat16``
    (the default, and what the paper used) does not have this problem.
    """
    from diffusers import StableDiffusionXLPipeline

    logger.info("Loading SDXL base model: %s", model_path)

    model_dir = Path(model_path).expanduser()
    has_plain = (model_dir / "unet" / "diffusion_pytorch_model.safetensors").exists()
    has_fp16 = (model_dir / "unet" / "diffusion_pytorch_model.fp16.safetensors").exists()
    variants = ["fp16", None] if (has_fp16 and not has_plain) or dtype == torch.float16 else [None, "fp16"]

    pipe, errors = None, []
    for variant in variants:
        kwargs = {"torch_dtype": dtype, "use_safetensors": True}
        if variant is not None:
            kwargs["variant"] = variant
        try:
            pipe = StableDiffusionXLPipeline.from_pretrained(model_path, **kwargs)
            break
        except Exception as exc:  # noqa: BLE001 - collect and report all attempts
            errors.append(f"variant={variant}: {exc}")
    if pipe is None:
        raise RuntimeError(
            f"Failed to load SDXL from {model_path}. Attempts:\n  " + "\n  ".join(errors)
        )

    pipe.to(device)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        pipe.to(dtype=dtype)
        if dtype == torch.float16:
            pipe.vae.to(dtype=torch.float32)
            logger.info("Upcast VAE to fp32 (fp16 mode) to avoid colour artifacts")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def apply_waveft_scale_multiplier(pipe, multiplier: float) -> int:
    """Scale every WaveFT layer's strength in place; return the layer count.

    Returns 0 when ``multiplier`` is 1.0 or the UNet has no WaveFT layers, which
    lets the caller warn about a multiplier that silently did nothing.
    """
    if abs(multiplier - 1.0) < 1e-8:
        return 0
    updated = 0
    for module in pipe.unet.modules():
        scaling = getattr(module, "waveft_scaling", None)
        if isinstance(scaling, dict):
            for key in list(scaling):
                try:
                    scaling[key] = float(scaling[key]) * float(multiplier)
                except (TypeError, ValueError):
                    continue
            updated += 1
    return updated


def load_sdxl_adapter(
    pipe,
    adapter_path: str,
    adapter_name: str = "default",
    peft_source_dir: str | None = None,
    waveft_scale_multiplier: float = 1.0,
):
    """Attach a PEFT adapter to an SDXL pipeline's UNet."""
    load_dir = resolve_adapter_dir(adapter_path)
    _ensure_peft_source(peft_source_dir, _read_peft_type(load_dir))
    logger.info("Loading adapter: %s", load_dir)

    legacy_lora = Path(load_dir) / "pytorch_lora_weights.safetensors"
    if legacy_lora.exists():
        attempts = (
            lambda: pipe.load_lora_weights(load_dir, weight_name=legacy_lora.name, adapter_name=adapter_name),
            lambda: pipe.load_lora_weights(load_dir, adapter_name=adapter_name),
            lambda: pipe.load_lora_weights(load_dir, weight_name=legacy_lora.name),
            lambda: pipe.load_lora_weights(load_dir),
        )
        last_exc = None
        for attempt in attempts:
            try:
                attempt()
                break
            except Exception as exc:  # noqa: BLE001 - signature varies by diffusers version
                last_exc = exc
        else:
            raise RuntimeError(f"Failed to load legacy LoRA weights from {load_dir}: {last_exc}")
    else:
        from peft import PeftModel

        if isinstance(pipe.unet, PeftModel):
            pipe.unet.load_adapter(load_dir, adapter_name=adapter_name)
            pipe.unet.set_adapter(adapter_name)
        else:
            pipe.unet = PeftModel.from_pretrained(pipe.unet, load_dir, adapter_name=adapter_name)

    if abs(waveft_scale_multiplier - 1.0) > 1e-8:
        changed = apply_waveft_scale_multiplier(pipe, waveft_scale_multiplier)
        if changed:
            logger.info("Scaled %d WaveFT layers by %.4f", changed, waveft_scale_multiplier)
        else:
            logger.warning(
                "waveft_scale_multiplier=%.4f was requested but no WaveFT layers were found",
                waveft_scale_multiplier,
            )
    return pipe


def unload_sdxl_adapter(pipe, adapter_name: str = "default") -> None:
    """Detach an adapter, restoring the pristine base UNet.

    Deleting the last PEFT adapter leaves the wrapper modules
    (``lora.Linear``, ``shira.Linear``, ...) in place, which then collide with a
    differently-typed adapter loaded next. So once the final adapter is gone the
    UNet is fully unwrapped -- this is what makes it safe to sweep several
    methods in one process, as ``compute_cfs.py`` does.
    """
    try:
        from peft import PeftModel

        if isinstance(pipe.unet, PeftModel) and adapter_name in getattr(pipe.unet, "peft_config", {}):
            pipe.unet.delete_adapter(adapter_name)
            if not pipe.unet.peft_config:
                pipe.unet = pipe.unet.base_model.unload()
            logger.info("Deleted adapter: %s", adapter_name)
            return
    except Exception as exc:  # noqa: BLE001
        logger.debug("PEFT unload path did not apply: %s", exc)

    for label, unload in (
        ("diffusers adapter", lambda: pipe.delete_adapters(adapter_name)),
        ("legacy LoRA weights", pipe.unload_lora_weights),
    ):
        try:
            unload()
            logger.info("Unloaded %s", label)
            return
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s unload path did not apply: %s", label, exc)

    logger.warning("No adapter was unloaded from the pipeline (adapter_name=%s)", adapter_name)


# ── FLUX.1 ────────────────────────────────────────────────────────────────────

def load_flux_pipeline(model_path: str = FLUX_BASE_MODEL, device: str = "cuda"):
    """Load FLUX.1-dev in bf16.

    Returns ``(pipe, base_transformer)``. Hold on to ``base_transformer``: PEFT
    adapters replace ``pipe.transformer`` outright, and restoring the original
    object is how :func:`unload_flux_adapter` detaches them.
    """
    from diffusers import FluxPipeline

    logger.info("Loading FLUX base model: %s", model_path)
    pipe = FluxPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    pipe.to(device)
    pipe.vae.to(dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    return pipe, pipe.transformer


def load_flux_adapter(pipe, base_transformer, adapter_path: str, method: str):
    """Attach an adapter to a FLUX pipeline's transformer.

    ``method == "lora"`` takes the diffusers LoRA path; every other PEFT type
    wraps the transformer with ``PeftModel``.
    """
    if method == "lora":
        pipe.load_lora_weights(adapter_path, weight_name="pytorch_lora_weights.safetensors")
    else:
        from peft import PeftModel

        pipe.transformer = PeftModel.from_pretrained(base_transformer, adapter_path)
        pipe.transformer = pipe.transformer.to(dtype=torch.bfloat16)
    return pipe


def unload_flux_adapter(pipe, base_transformer, method: str) -> None:
    """Detach a FLUX adapter, restoring ``base_transformer``."""
    if method == "lora":
        pipe.unload_lora_weights()
    else:
        pipe.transformer = base_transformer
