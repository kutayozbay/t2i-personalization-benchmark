from __future__ import annotations

from contextlib import nullcontext
import logging
import os
import tempfile
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch

from benchmark.metrics.hf_utils import clip_image_features, clip_text_features

logger = logging.getLogger(__name__)


def _mean_or_nan(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(values))


def _align_prompts(prompts: Sequence[str] | None, n: int) -> List[str]:
    if n <= 0:
        return []
    if not prompts:
        return [""] * n
    p = [str(x) for x in prompts if str(x).strip()]
    if not p:
        return [""] * n
    if len(p) >= n:
        return p[:n]
    return p + [p[-1]] * (n - len(p))


def _to_float_list(value) -> List[float]:
    if value is None:
        return []
    if isinstance(value, (float, int)):
        return [float(value)]
    if isinstance(value, torch.Tensor):
        return [float(x) for x in value.detach().cpu().flatten().tolist()]
    if isinstance(value, np.ndarray):
        return [float(x) for x in value.reshape(-1).tolist()]
    if isinstance(value, dict):
        out: List[float] = []
        for v in value.values():
            out.extend(_to_float_list(v))
        return out
    if isinstance(value, (list, tuple)):
        out: List[float] = []
        for v in value:
            out.extend(_to_float_list(v))
        return out
    try:
        return [float(value)]
    except Exception:
        return []


def _is_hf_offline() -> bool:
    flag = os.getenv("HF_HUB_OFFLINE", "").strip().lower()
    return flag not in {"", "0", "false", "no"}


def _call_scoring_variants(fn, variants):
    last_exc = None
    for variant in variants:
        try:
            kind = variant.get("kind", "kwargs")
            if kind == "args":
                return fn(*variant.get("payload", []))
            return fn(**variant.get("payload", {}))
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    raise RuntimeError(f"All score() call variants failed: {last_exc}")


def _autocast_disabled(device: str):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return torch.autocast(device_type="cuda", enabled=False)
    return nullcontext()


def _move_batch_to_device(batch, device: str, float_dtype: torch.dtype | None = None):
    moved = {}
    for key, value in batch.items():
        if not isinstance(value, torch.Tensor):
            moved[key] = value
            continue
        if value.is_floating_point():
            moved[key] = value.to(device=device, dtype=float_dtype or value.dtype)
        else:
            moved[key] = value.to(device=device)
    return moved


class PickScoreMetric:
    """Prompt-image preference score from PickScore_v1."""

    def __init__(
        self,
        device: str = "cuda",
        model_id: str = "yuvalkirstain/PickScore_v1",
        processor_id: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
    ):
        self.device = device
        self.name = "PickScore"
        self.model = None
        self.processor = None
        self._enabled = False
        try:
            from transformers import AutoModel, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(processor_id)
            self.model = AutoModel.from_pretrained(model_id, use_safetensors=True).to(device)
            self.model = self.model.float()
            self.model.eval()
            self._enabled = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("PickScore disabled: %s", exc)

    def evaluate(self, gen_images, ref_images=None, prompts: Sequence[str] | None = None) -> float:
        if not self._enabled or not gen_images:
            return float("nan")

        prompts = _align_prompts(prompts, len(gen_images))
        if not any(prompts):
            return float("nan")

        try:
            text_inputs = _move_batch_to_device(
                self.processor(
                    text=prompts,
                    padding=True,
                    truncation=True,
                    max_length=77,
                    return_tensors="pt",
                ),
                self.device,
                float_dtype=torch.float32,
            )
            image_inputs = _move_batch_to_device(
                self.processor(images=gen_images, return_tensors="pt"),
                self.device,
                float_dtype=torch.float32,
            )

            with torch.no_grad():
                with _autocast_disabled(self.device):
                    self.model.float()  # defensive: re-assert float32 in case global dtype was corrupted
                    image_embs = clip_image_features(self.model, **image_inputs).float()
                    text_embs = clip_text_features(self.model, **text_inputs).float()
                    image_embs = image_embs / image_embs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    text_embs = text_embs / text_embs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    logits = (text_embs * image_embs).sum(dim=-1)
                    if hasattr(self.model, "logit_scale"):
                        logits = logits * self.model.logit_scale.float().exp()
            return float(logits.mean().item())
        except Exception as exc:  # noqa: BLE001
            logger.warning("PickScore evaluate failed: %s", exc)
            return float("nan")


class HPSv3Metric:
    """Human Preference Score v3 wrapper."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.name = "HPSv3"
        self._enabled = False
        self._hpsv3 = None
        self._inferencer = None
        self._mode = None
        try:
            import hpsv3

            self._hpsv3 = hpsv3
            if hasattr(hpsv3, "score"):
                # Older API: module-level score(...)
                self._mode = "score_fn"
                self._enabled = True
            elif hasattr(hpsv3, "HPSv3RewardInferencer"):
                # Newer API: instantiate inferencer then call reward(...)
                self._inferencer = hpsv3.HPSv3RewardInferencer(device=device)
                self._mode = "inferencer"
                self._enabled = True
            else:
                raise RuntimeError("Unsupported hpsv3 API: neither score() nor HPSv3RewardInferencer found")
        except Exception as exc:  # noqa: BLE001
            logger.warning("HPSv3 disabled: %s", exc)

    def _call_hps(self, image_paths: List[str], prompts: List[str]):
        if self._mode == "score_fn":
            assert self._hpsv3 is not None
            attempts = [
                lambda: self._hpsv3.score(image_paths=image_paths, prompts=prompts),
                lambda: self._hpsv3.score(prompts=prompts, image_paths=image_paths),
                lambda: self._hpsv3.score(image_paths, prompts),
                lambda: self._hpsv3.score(prompts, image_paths),
            ]
            last_exc = None
            for attempt in attempts:
                try:
                    return attempt()
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
            raise RuntimeError(f"Unable to call hpsv3.score with known signatures: {last_exc}")

        if self._mode == "inferencer":
            assert self._inferencer is not None
            return self._inferencer.reward(image_paths=image_paths, prompts=prompts)

        raise RuntimeError("HPSv3 metric is not in a callable mode.")

    @staticmethod
    def _to_hps_score_list(value) -> List[float]:
        """
        Normalize HPSv3 outputs into one scalar per image.

        New inferencer API returns tensor shape [N, 2] (mu, sigma).
        We use mu as the scalar score.
        """
        if isinstance(value, torch.Tensor):
            v = value.detach().cpu()
            if v.ndim == 2 and v.shape[1] >= 1:
                return [float(x) for x in v[:, 0].tolist()]
            return [float(x) for x in v.flatten().tolist()]
        if isinstance(value, np.ndarray):
            if value.ndim == 2 and value.shape[1] >= 1:
                return [float(x) for x in value[:, 0].tolist()]
            return [float(x) for x in value.reshape(-1).tolist()]
        return _to_float_list(value)

    def evaluate(self, gen_images, ref_images=None, prompts: Sequence[str] | None = None) -> float:
        if not self._enabled or not gen_images:
            return float("nan")
        prompts = _align_prompts(prompts, len(gen_images))
        if not any(prompts):
            return float("nan")

        temp_dir = Path(tempfile.mkdtemp(prefix="hpsv3_eval_"))
        image_paths: List[str] = []
        try:
            for idx, image in enumerate(gen_images):
                path = temp_dir / f"img_{idx:04d}.png"
                image.save(path)
                image_paths.append(str(path))
            scores = self._to_hps_score_list(self._call_hps(image_paths, prompts))
            return _mean_or_nan(scores)
        except Exception as exc:  # noqa: BLE001
            logger.warning("HPSv3 evaluate failed: %s", exc)
            return float("nan")
        finally:
            for p in image_paths:
                try:
                    Path(p).unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                temp_dir.rmdir()
            except Exception:
                pass


class VQAPromptMetric:
    """
    Prompt-conditioned VQA metric.

    For each image, asks a yes/no question derived from the prompt and returns
    mean confidence of "yes".
    """

    def __init__(
        self,
        device: str = "cuda",
        model_id: str = "dandelin/vilt-b32-finetuned-vqa",
        question_template: str = "Does this image show {prompt}?",
    ):
        self.device = device
        self.name = "VQA Prompt"
        self.question_template = question_template
        self.pipe = None
        self._enabled = False
        try:
            from transformers import pipeline

            pipe_device = 0 if device.startswith("cuda") else -1
            self.pipe = pipeline(
                task="visual-question-answering",
                model=model_id,
                device=pipe_device,
            )
            self._enabled = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("VQA Prompt metric disabled: %s", exc)

    def _yes_score(self, outputs) -> float:
        if outputs is None:
            return 0.0
        if isinstance(outputs, dict):
            outputs = [outputs]
        yes_tokens = {"yes", "true", "correct", "right"}
        score = 0.0
        for item in outputs:
            answer = str(item.get("answer", "")).strip().lower()
            conf = float(item.get("score", 0.0))
            if answer in yes_tokens or answer.startswith("yes"):
                score += conf
        return min(score, 1.0)

    def evaluate(self, gen_images, ref_images=None, prompts: Sequence[str] | None = None) -> float:
        if not self._enabled or not gen_images:
            return float("nan")

        prompts = _align_prompts(prompts, len(gen_images))
        if not any(prompts):
            return float("nan")

        scores: List[float] = []
        for image, prompt in zip(gen_images, prompts):
            try:
                question = self.question_template.format(prompt=prompt)
                out = self.pipe(image=image, question=question, top_k=5)
                scores.append(self._yes_score(out))
            except Exception as exc:  # noqa: BLE001
                logger.warning("VQA evaluate failed for one sample: %s", exc)
        return _mean_or_nan(scores)
