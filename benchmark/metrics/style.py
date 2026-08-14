"""Style-consistency metrics: Style Loss (Gram matrices) and LPIPS."""
import logging

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import vgg19, VGG19_Weights

logger = logging.getLogger(__name__)

class StyleLossMetric:
    """Computes Style Loss using VGG Gram Matrices (Gatys et al.)"""
    def __init__(self, device="cuda"):
        self.device = device
        self.name = "Style Loss"
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features.to(device).eval()
        # Extract style layers
        self.style_layers = [1, 6, 11, 20, 29]  # relu1_1, relu2_1, relu3_1, relu4_1, relu5_1
        self.model = vgg
        
        # Normalization for VGG
        self.mean = torch.tensor([0.485, 0.456, 0.406]).to(device).view(-1, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).to(device).view(-1, 1, 1)

    def gram_matrix(self, input):
        a, b, c, d = input.size() 
        features = input.view(a * b, c * d) 
        G = torch.mm(features, features.t())
        return G.div(a * b * c * d)

    def get_features(self, image_tensor):
        features = []
        x = image_tensor
        for i, layer in enumerate(self.model):
            x = layer(x)
            if i in self.style_layers:
                features.append(x)
        return features

    def preprocess(self, img):
        # PIL to Tensor
        import torchvision.transforms as T
        t = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor(),
        ])
        return t(img).to(self.device).unsqueeze(0)

    def evaluate(self, gen_images, ref_images, prompts=None):
        if not ref_images or not gen_images:
            return 0.0

        # Compute average Gram matrices for reference images
        ref_grams = [[] for _ in self.style_layers]
        
        for img in ref_images:
            tensor = self.preprocess(img)
            tensor = (tensor - self.mean) / self.std
            feats = self.get_features(tensor)
            for i, f in enumerate(feats):
                ref_grams[i].append(self.gram_matrix(f))
        
        # Average reference grams
        avg_ref_grams = [torch.stack(gs).mean(dim=0) for gs in ref_grams]

        total_loss = 0.0
        for img in gen_images:
            tensor = self.preprocess(img)
            tensor = (tensor - self.mean) / self.std
            gen_feats = self.get_features(tensor)
            
            img_loss = 0.0
            for i, f in enumerate(gen_feats):
                G = self.gram_matrix(f)
                img_loss += torch.mean((G - avg_ref_grams[i])**2)
            total_loss += img_loss.item()

        return total_loss / len(gen_images)


class LPIPSMetric:
    """
    Learned Perceptual Image Patch Similarity.

    Lower is better. For each generated image, we compute LPIPS against every
    reference image and keep the minimum distance, then average across the
    generated set. This avoids over-penalizing valid pose/background changes.
    """

    def __init__(self, device="cuda", backbone="alex", image_size=256):
        self.device = device
        self.name = "LPIPS"
        self.image_size = int(image_size)
        self._enabled = False
        self.model = None
        self.transform = T.Compose([
            T.Resize((self.image_size, self.image_size)),
            T.ToTensor(),
        ])
        try:
            import lpips

            self.model = lpips.LPIPS(net=backbone).to(device).eval()
            self._enabled = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("LPIPS disabled: %s", exc)

    def _to_tensor(self, image):
        return self.transform(image).unsqueeze(0).to(self.device, dtype=torch.float32)

    def evaluate(self, gen_images, ref_images, prompts=None):
        if not self._enabled or not ref_images or not gen_images:
            return float("nan")

        try:
            with torch.no_grad():
                ref_batch = torch.cat([self._to_tensor(img) for img in ref_images], dim=0)
                per_image_scores = []
                for image in gen_images:
                    gen_tensor = self._to_tensor(image)
                    gen_batch = gen_tensor.repeat(ref_batch.shape[0], 1, 1, 1)
                    distances = self.model(gen_batch, ref_batch, normalize=True).view(-1)
                    per_image_scores.append(float(distances.min().item()))
            if not per_image_scores:
                return float("nan")
            return float(sum(per_image_scores) / len(per_image_scores))
        except Exception as exc:  # noqa: BLE001
            logger.warning("LPIPS evaluate failed: %s", exc)
            return float("nan")
