import torch
import numpy as np
from transformers import CLIPProcessor, CLIPModel
from scipy.spatial.distance import pdist, squareform

from benchmark.metrics.hf_utils import (
    clip_image_features,
    is_hf_offline,
    load_model_with_safetensor_fallback,
    resolve_model_source,
)


class VendiScoreMetric:
    """Computes Vendi Score (Diversity) on CLIP embeddings."""
    def __init__(self, device="cuda"):
        self.device = device
        self.name = "Vendi Score"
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

    def evaluate(self, gen_images, ref_images=None, prompts=None):
        if not gen_images:
            return 0.0
            
        inputs = self.processor(images=gen_images, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            features = clip_image_features(self.model, **inputs)
            features = features / features.norm(dim=-1, keepdim=True)
            X = features.cpu().numpy()
            
        # Compute Kernel Matrix (Cosine Similarity)
        # K = X * X.T
        K = X @ X.T
        
        # Vendi Score = exp(Entropy(Eigenvalues(K/n)))
        n = K.shape[0]
        if n < 2:
            return 1.0 # One sample has diversity 1
            
        evals = np.linalg.eigvalsh(K / n)
        # small epsilon for stability
        evals = evals[evals > 1e-10]
        ent = -np.sum(evals * np.log(evals))
        
        return np.exp(ent)
