import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel

from . import config


class DinoV3Encoder:
    def __init__(self, model_name: str = config.DINOV3_MODEL_NAME, hf_token: str | None = config.HF_TOKEN):
        if not hf_token:
            raise RuntimeError(
                "HF_TOKEN is required to load the gated DINOv3 model "
                f"'{model_name}'. Set it in .env."
            )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_name, token=hf_token)
        self.model = AutoModel.from_pretrained(model_name, token=hf_token).to(self.device).eval()

    @torch.no_grad()
    def _forward_batch(self, images: list) -> np.ndarray:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        if getattr(outputs, "pooler_output", None) is not None:
            embeddings = outputs.pooler_output
        else:
            embeddings = outputs.last_hidden_state[:, 0, :]
        return embeddings.cpu().numpy()

    def encode_image(self, image) -> np.ndarray:
        return self._forward_batch([image])[0]

    def encode_images(self, images: list, batch_size: int = 16) -> np.ndarray:
        results = []
        for i in range(0, len(images), batch_size):
            results.append(self._forward_batch(images[i : i + batch_size]))
        return np.concatenate(results, axis=0)
