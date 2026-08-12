import base64
import io

from PIL import Image

from . import config, llm_extractor
from .detector import GroundingDinoDetector, normalize_prompt
from .encoder import DinoV3Encoder
from .indexing import load_catalog_metadata, load_index
from .search import recommend
from .segmenter import SamSegmenter

_state = {}


def _log(msg: str) -> None:
    print(f"[pipeline] {msg}", flush=True)


def load_models():
    if not _state:
        _log("loading models (DINOv3, Grounding DINO, SAM, FAISS catalog)...")
        _state["encoder"] = DinoV3Encoder()
        _log("DINOv3 encoder loaded")
        _state["index"] = load_index()
        _state["catalog_df"] = load_catalog_metadata()
        _log(f"FAISS catalog loaded ({_state['index'].ntotal} products)")
        _state["detector"] = GroundingDinoDetector()
        _log("Grounding DINO detector loaded")
        _state["segmenter"] = SamSegmenter()
        _log("SAM segmenter loaded")
        _log("all models ready")
    return _state


def _flatten_on_white(rgba_image: Image.Image) -> Image.Image:
    """DINOv3's image processor expects RGB; composite the alpha-masked
    cutout onto a white background before embedding it."""
    background = Image.new("RGB", rgba_image.size, (255, 255, 255))
    background.paste(rgba_image, mask=rgba_image.split()[3])
    return background


def _encode_image_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _whole_image_search(image: Image.Image, top_k: int) -> dict:
    state = load_models()
    _log("no object detected/requested -> searching FAISS on the whole image")
    results = recommend(image, state["encoder"], state["index"], state["catalog_df"], top_k=top_k)
    _log(f"FAISS search done, {len(results)} results")
    return {
        "mode": "whole_image",
        "objects": [
            {
                "label": None,
                "box": None,
                "score": None,
                "cutout_image_base64": None,
                "results": results.to_dict(orient="records"),
            }
        ],
    }


def run_query(user_text: str | None, image: Image.Image, top_k: int = config.TOP_K) -> dict:
    state = load_models()
    image = image.convert("RGB")

    if not user_text or not user_text.strip():
        _log("stage 1/4: no text provided by user")
        return _whole_image_search(image, top_k)

    _log(f"stage 1/4: asking LLM ({config.AGENT_MODEL}) whether the text names a specific product...")
    intent = llm_extractor.classify_intent(user_text)
    _log(f"LLM flag mentions_product={intent.mentions_product}, objects={intent.objects}")
    if not intent.mentions_product or not intent.objects:
        _log("no specific product mentioned -> falling back to whole-image DINOv3 search")
        return _whole_image_search(image, top_k)
    prompt = normalize_prompt(" . ".join(intent.objects))
    _log(f"Grounding DINO prompt: '{prompt}'")

    _log("stage 2/4: running Grounding DINO object detection...")
    detections = state["detector"].predict(image, prompt)
    if not detections:
        _log("Grounding DINO found no matching objects")
        return _whole_image_search(image, top_k)
    _log(f"Grounding DINO found {len(detections)} object(s): "
         + ", ".join(f"{d.label} ({d.score:.2f})" for d in detections))

    _log("stage 3/4: running SAM segmentation on each detected box...")
    boxes = [d.box for d in detections]
    cutouts = state["segmenter"].segment(image, boxes)
    _log(f"SAM produced {len(cutouts)} cut-out object image(s)")

    _log("stage 4/4: encoding each cut-out with DINOv3 and searching FAISS catalog...")
    objects = []
    for detection, cutout in zip(detections, cutouts):
        crop_rgb = _flatten_on_white(cutout)
        results = recommend(crop_rgb, state["encoder"], state["index"], state["catalog_df"], top_k=top_k)
        _log(f"  '{detection.label}': {len(results)} product matches found")
        objects.append(
            {
                "label": detection.label,
                "box": list(detection.box),
                "score": detection.score,
                "cutout_image_base64": _encode_image_base64(cutout),
                "results": results.to_dict(orient="records"),
            }
        )

    _log("done")
    return {"mode": "detected", "objects": objects}
