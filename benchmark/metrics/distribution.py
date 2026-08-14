
from __future__ import annotations

import logging
from typing import List

import torch
from transformers import CLIPModel, CLIPProcessor

from benchmark.metrics.hf_utils import clip_image_features, is_hf_offline, resolve_model_source

logger = logging.getLogger(__name__)


class CMMDMetric:
    """
    CLIP-based MMD (CMMD) with an RBF kernel.

    Lower CMMD is better. This implementation uses:
    - CLIP image embeddings
    - L2-normalized features
    - unbiased MMD^2 estimator
    - median-distance bandwidth heuristic
    """

    def __init__(
        self,
        device: str = "cuda",
        clip_model_id: str = "openai/clip-vit-base-patch32",
        batch_size: int = 16,
        sigma: float | None = None,
        max_bandwidth_samples: int = 512,
    ):
        self.device = device
        self.name = "CMMD"
        self.batch_size = max(1, int(batch_size))
        self.fixed_sigma = sigma
        self.max_bandwidth_samples = max(32, int(max_bandwidth_samples))
        self._enabled = False

        local_files_only = is_hf_offline()
        source = resolve_model_source(clip_model_id, offline=local_files_only)
        try:
            self.model = CLIPModel.from_pretrained(
                source,
                local_files_only=local_files_only,
            ).to(device)
            self.processor = CLIPProcessor.from_pretrained(
                source,
                local_files_only=local_files_only,
            )
            self.model.eval()
            self._enabled = True
        except Exception as exc:  # noqa: BLE001
            self.model = None
            self.processor = None
            logger.warning("CMMD disabled: %s", exc)

    def _embed_images(self, images: List) -> torch.Tensor:
        if not self._enabled:
            raise RuntimeError("CMMD metric is disabled.")
        feats: List[torch.Tensor] = []
        for start in range(0, len(images), self.batch_size):
            batch = images[start : start + self.batch_size]
            inputs = self.processor(images=batch, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                batch_feats = clip_image_features(self.model, **inputs)
                batch_feats = batch_feats / batch_feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            feats.append(batch_feats)
        return torch.cat(feats, dim=0)

    @staticmethod
    def _pairwise_sqdist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x2 = (x * x).sum(dim=1, keepdim=True)
        y2 = (y * y).sum(dim=1, keepdim=True).transpose(0, 1)
        return (x2 + y2 - 2.0 * (x @ y.transpose(0, 1))).clamp_min(0.0)

    def _estimate_sigma(self, x: torch.Tensor, y: torch.Tensor) -> float:
        if self.fixed_sigma is not None:
            return float(max(self.fixed_sigma, 1e-6))

        z = torch.cat([x, y], dim=0)
        if z.shape[0] > self.max_bandwidth_samples:
            # Deterministic sub-sampling keeps runs reproducible.
            idx = torch.linspace(
                0, z.shape[0] - 1, steps=self.max_bandwidth_samples, device=z.device
            ).long()
            z = z[idx]

        d = torch.cdist(z, z, p=2.0)
        iu = torch.triu_indices(d.shape[0], d.shape[1], offset=1, device=d.device)
        vals = d[iu[0], iu[1]]
        vals = vals[torch.isfinite(vals) & (vals > 0)]
        if vals.numel() == 0:
            return 1.0

        sigma = float(vals.median().item())
        if not torch.isfinite(torch.tensor(sigma)) or sigma <= 0:
            return 1.0
        return sigma

    def _rbf_kernel(self, x: torch.Tensor, y: torch.Tensor, sigma: float) -> torch.Tensor:
        sqdist = self._pairwise_sqdist(x, y)
        denom = 2.0 * max(sigma, 1e-6) ** 2
        return torch.exp(-sqdist / denom)

    def _mmd2_unbiased(self, x: torch.Tensor, y: torch.Tensor, sigma: float) -> torch.Tensor:
        n = x.shape[0]
        m = y.shape[0]
        if n < 2 or m < 2:
            return torch.tensor(float("nan"), device=x.device)

        k_xx = self._rbf_kernel(x, x, sigma)
        k_yy = self._rbf_kernel(y, y, sigma)
        k_xy = self._rbf_kernel(x, y, sigma)

        sum_xx = (k_xx.sum() - torch.diagonal(k_xx).sum()) / (n * (n - 1))
        sum_yy = (k_yy.sum() - torch.diagonal(k_yy).sum()) / (m * (m - 1))
        sum_xy = k_xy.mean()
        return sum_xx + sum_yy - 2.0 * sum_xy

    def evaluate(self, gen_images, ref_images, prompts=None):
        if not self._enabled:
            return float("nan")
        if not ref_images or not gen_images:
            return float("nan")

        try:
            gen_feats = self._embed_images(list(gen_images))
            ref_feats = self._embed_images(list(ref_images))
            sigma = self._estimate_sigma(gen_feats, ref_feats)
            mmd2 = self._mmd2_unbiased(gen_feats, ref_feats, sigma)
            if not torch.isfinite(mmd2):
                return float("nan")
            return float(max(0.0, mmd2.item()))
        except Exception as exc:  # noqa: BLE001
            logger.warning("CMMD evaluate failed: %s", exc)
            return float("nan")
