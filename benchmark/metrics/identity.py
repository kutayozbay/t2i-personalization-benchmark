"""Subject-fidelity metrics.

Only the DINOv2 appearance metric is part of DreamBooth-Ext. The face-identity
metrics used during development were removed together with the human subjects
(see the responsible-use note in the README).
"""
import logging

import torch
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

from benchmark.metrics.hf_utils import (
    clip_image_features,
    is_hf_offline,
    load_model_with_safetensor_fallback,
    resolve_model_source,
)

logger = logging.getLogger(__name__)

DINOV2_CHECKPOINT = "facebook/dinov2-base"


class DINOv2Metric:
    """DINOv2 subject-fidelity metric (reported as ``DINOv2`` in the paper).

    Cosine similarity between the CLS-token feature of each generated image and
    the mean CLS-token feature of the subject's reference images.

    Checkpoint: ``facebook/dinov2-base`` (ViT-B/14, 768-d). Note that the CFS
    embedder in :mod:`benchmark.metrics.cfs` deliberately uses the larger
    ``facebook/dinov2-large`` (ViT-L/14, 1024-d), matching paper Sec. 4.2.
    """

    def __init__(self, device="cuda"):
        self.device = device
        self.name = "DINOv2 Identity"
        self.processor = AutoImageProcessor.from_pretrained(DINOV2_CHECKPOINT)
        self.model = AutoModel.from_pretrained(
            DINOV2_CHECKPOINT, use_safetensors=True
        ).to(device)

    def evaluate(self, gen_images, ref_images, prompts=None):
        if not ref_images or not gen_images:
            return float("nan")

        with torch.no_grad():
            inputs_ref = self.processor(images=ref_images, return_tensors="pt").to(self.device)
            outputs_ref = self.model(**inputs_ref)
            ref_feats = outputs_ref.last_hidden_state[:, 0, :]  # CLS token
            ref_feats = ref_feats / ref_feats.norm(dim=-1, keepdim=True)
            ref_mean = ref_feats.mean(dim=0, keepdim=True)
            ref_mean = ref_mean / ref_mean.norm(dim=-1, keepdim=True)

            inputs_gen = self.processor(images=gen_images, return_tensors="pt").to(self.device)
            outputs_gen = self.model(**inputs_gen)
            gen_feats = outputs_gen.last_hidden_state[:, 0, :]
            gen_feats = gen_feats / gen_feats.norm(dim=-1, keepdim=True)

            sims = torch.mm(gen_feats, ref_mean.t())

        return sims.mean().item()


class CLIPIMetric:
    """CLIP-I subject-fidelity metric (reported as ``CLIP-I`` in the paper).

    Cosine similarity between the CLIP image embedding of each generated image
    and the mean CLIP image embedding of the subject's reference images.
    Softer and more semantic than DINOv2; reported alongside it.

    Checkpoint: ``openai/clip-vit-base-patch32``.
    """
    def __init__(self, device="cuda"):
        self.device = device
        self.name = "CLIP-I"
        offline = is_hf_offline()
        source = resolve_model_source("openai/clip-vit-base-patch32", offline=offline)
        self.model = load_model_with_safetensor_fallback(
            CLIPModel,
            "openai/clip-vit-base-patch32",
            offline=offline,
            use_safetensors=True,
        ).to(device)
        self.processor = CLIPProcessor.from_pretrained(
            source,
            local_files_only=offline,
        )

    def evaluate(self, gen_images, ref_images, prompts=None):
        if not ref_images or not gen_images:
            return float("nan")
             
        inputs_ref = self.processor(images=ref_images, return_tensors="pt", padding=True).to(self.device)
        inputs_gen = self.processor(images=gen_images, return_tensors="pt", padding=True).to(self.device)
        
        with torch.no_grad():
            ref_feats = clip_image_features(self.model, **inputs_ref)
            ref_feats = ref_feats / ref_feats.norm(dim=-1, keepdim=True)
            ref_mean = ref_feats.mean(dim=0, keepdim=True)
            ref_mean = ref_mean / ref_mean.norm(dim=-1, keepdim=True)

            gen_feats = clip_image_features(self.model, **inputs_gen)
            gen_feats = gen_feats / gen_feats.norm(dim=-1, keepdim=True)
            
            sims = torch.mm(gen_feats, ref_mean.t())
            
        return sims.mean().item()
