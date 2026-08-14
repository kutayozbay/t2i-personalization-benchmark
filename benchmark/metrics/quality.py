import logging

try:
    import ImageReward as RM
except ImportError:
    RM = None

logger = logging.getLogger(__name__)

class ImageRewardMetric:
    """Computes ImageReward score (text-image alignment preference)."""
    def __init__(self, device="cuda"):
        self.device = device
        self.name = "ImageReward"
        try:
            if RM:
                self.model = RM.load("ImageReward-v1.0", device=device)
            else:
                self.model = None
                logger.warning("ImageReward module not found. Metric disabled.")
        except Exception as exc:
            self.model = None
            logger.warning("ImageReward model could not be loaded: %s", exc)

    def evaluate(self, gen_images, ref_images=None, prompts=None):
        if not self.model or not gen_images or not prompts:
            return float("nan")
            
        scores = []
        for i, img in enumerate(gen_images):
            try:
                prompt = prompts[i] if i < len(prompts) else prompts[-1]
                score = self.model.score(prompt, img)
                scores.append(score)
            except Exception as e:
                logger.warning("ImageReward evaluate failed for one sample: %s", e)
                
        return sum(scores) / len(scores) if scores else float("nan")
