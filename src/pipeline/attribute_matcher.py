import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from . import config


class AttributeMatcher:
    """Zero-shot attribute check (color, material, pattern, ...) for
    composed-image-retrieval-style queries, e.g. 'this watch but in red'.
    No training data needed - classifies image content directly against a
    target caption vs. a neutral baseline caption for that same image."""

    def __init__(self, model_id: str = config.CLIP_MODEL_ID, device: str = config.DEVICE):
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def score(self, image: Image.Image, attribute_value: str, object_label: str) -> float:
        """Returns P(image matches the target attribute) vs. a neutral
        baseline caption for the same object, in [0, 1]. Higher = better
        match for the requested attribute (e.g. 'red')."""
        candidates = [
            f"a {attribute_value} {object_label}",
            f"a {object_label}",
        ]
        inputs = self.processor(
            text=candidates, images=image.convert("RGB"), return_tensors="pt", padding=True
        ).to(self.device)
        outputs = self.model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=-1)[0]
        return float(probs[0])

    @torch.no_grad()
    def score_batch(self, images: list, attribute_value: str, object_label: str) -> list:
        return [self.score(img, attribute_value, object_label) for img in images]
