from dataclasses import dataclass

import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from . import config


@dataclass
class Detection:
    box: tuple  # (x1, y1, x2, y2) absolute pixel coords
    score: float
    label: str


def normalize_prompt(text_prompt: str) -> str:
    phrases = [p.strip().lower() for p in text_prompt.replace("_", " ").split(".") if p.strip()]
    return " . ".join(phrases) + " ." if phrases else ""


class GroundingDinoDetector:
    def __init__(
        self,
        model_id: str = config.GROUNDING_DINO_MODEL_ID,
        device: str = config.DEVICE,
    ):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def predict(
        self,
        image,
        text_prompt: str,
        box_threshold: float = config.GROUNDING_DINO_BOX_THRESHOLD,
        text_threshold: float = config.GROUNDING_DINO_TEXT_THRESHOLD,
    ) -> list[Detection]:
        caption = normalize_prompt(text_prompt)
        if not caption:
            return []

        inputs = self.processor(images=image, text=caption, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]

        labels = results.get("text_labels", results.get("labels"))
        detections = []
        for box, score, label in zip(results["boxes"], results["scores"], labels):
            detections.append(
                Detection(
                    box=tuple(box.tolist()),
                    score=float(score),
                    label=label,
                )
            )
        return detections
