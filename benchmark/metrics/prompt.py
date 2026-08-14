import contextlib

import torch
from transformers import CLIPProcessor, CLIPModel

from benchmark.metrics.hf_utils import is_hf_offline, load_model_with_safetensor_fallback, resolve_model_source


class CLIPScoreMetric:
    def __init__(self, device="cuda"):
        self.device = device
        self.name = "CLIP Score"
        offline = is_hf_offline()
        source = resolve_model_source("openai/clip-vit-base-patch32", offline=offline)
        self.model = load_model_with_safetensor_fallback(
            CLIPModel,
            "openai/clip-vit-base-patch32",
            offline=offline,
            use_safetensors=True,
        ).to(device).float()  # always float32 regardless of global default dtype
        self.processor = CLIPProcessor.from_pretrained(
            source,
            local_files_only=offline,
        )

    def evaluate(self, gen_images, ref_images, prompts):
        if not gen_images or not prompts:
            return float("nan")

        prompts = [str(prompt).strip() for prompt in prompts]
        prompts = [prompt for prompt in prompts if prompt]
        if not prompts:
            return float("nan")

        if len(prompts) != len(gen_images):
            if len(prompts) == 1:
                prompts = prompts * len(gen_images)
            elif len(prompts) < len(gen_images):
                prompts = prompts + [prompts[-1]] * (len(gen_images) - len(prompts))
            else:
                prompts = prompts[:len(gen_images)]

        raw = self.processor(text=prompts, images=gen_images, return_tensors="pt", padding=True)
        # Explicitly cast float tensors to float32 to guard against corrupted global default dtype
        inputs = {
            k: v.to(device=self.device, dtype=torch.float32) if v.is_floating_point() else v.to(self.device)
            for k, v in raw.items()
        }

        ac = torch.autocast(device_type="cuda", enabled=False) if self.device.startswith("cuda") else contextlib.nullcontext()
        with torch.no_grad(), ac:
            self.model.float()  # defensive: re-assert float32 each call
            outputs = self.model(**inputs)
            image_embeds = outputs.image_embeds.float()
            text_embeds = outputs.text_embeds.float()
            image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
            sims = (image_embeds * text_embeds).sum(dim=-1)

        score = sims.mean()
        if not torch.isfinite(score):
            return float("nan")
        return score.item()
