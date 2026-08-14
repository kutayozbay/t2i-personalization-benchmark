"""
Concept Fidelity Score (CFS) helper — DINOv2 embedder for CFS.

Uses the SAME checkpoint and layer (facebook/dinov2-base, CLS token of
last_hidden_state) as DINOv2Metric in identity.py so CFS is consistent
with the existing identity metric.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

DINOV2_CHECKPOINT = "facebook/dinov2-large"  # ViT-L/14, 1024-d


class DINOv2Embedder:
    """Returns L2-normalised DINOv2 CLS embeddings (not a similarity score)."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(DINOV2_CHECKPOINT)
        self.model = AutoModel.from_pretrained(
            DINOV2_CHECKPOINT, use_safetensors=True
        ).to(device)
        self.model.eval()

    @torch.no_grad()
    def embed(self, images: list[Image.Image]) -> torch.Tensor:
        """Return (N, D) normalised embedding tensor for a list of PIL images."""
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        cls = outputs.last_hidden_state[:, 0, :]          # CLS token
        return F.normalize(cls, dim=-1)

    @torch.no_grad()
    def embed_single(self, image: Image.Image) -> torch.Tensor:
        """Return (D,) normalised embedding for one PIL image."""
        return self.embed([image])[0]


def cosine_drift(emb_base: torch.Tensor, emb_ft: torch.Tensor) -> float:
    """
    1 - cosine_similarity between two (D,) normalised embeddings.
    0 = no drift; 1 = maximum drift; 2 = anti-correlated (rare).
    """
    sim = F.cosine_similarity(emb_base.unsqueeze(0), emb_ft.unsqueeze(0)).item()
    return 1.0 - sim
