import numpy as np
import torch
from PIL import Image
from transformers import SamModel, SamProcessor

from . import config


class SamSegmenter:
    def __init__(self, model_id: str = config.SAM_MODEL_ID, device: str = config.DEVICE):
        self.device = device
        self.processor = SamProcessor.from_pretrained(model_id)
        self.model = SamModel.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def _mask_for_box(self, image: Image.Image, box: tuple) -> np.ndarray:
        inputs = self.processor(image, input_boxes=[[list(box)]], return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        masks = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]
        scores = outputs.iou_scores[0, 0]
        best = int(scores.argmax())
        return masks[0, best].numpy()

    def segment(self, image: Image.Image, boxes: list[tuple]) -> list[Image.Image]:
        """Box-prompted segmentation. Returns one alpha-masked RGBA cutout
        per box, cropped to that box's extent (background outside the mask
        is made transparent)."""
        image = image.convert("RGB")
        cutouts = []
        for box in boxes:
            mask = self._mask_for_box(image, box)
            rgba = np.array(image.convert("RGBA"))
            rgba[..., 3] = (mask * 255).astype(np.uint8)

            x1, y1, x2, y2 = (int(round(v)) for v in box)
            crop = Image.fromarray(rgba[y1:y2, x1:x2])
            cutouts.append(crop)
        return cutouts
