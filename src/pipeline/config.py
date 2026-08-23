import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
INDEX_PATH = ARTIFACTS_DIR / "catalog.faiss"
CATALOG_METADATA_PATH = ARTIFACTS_DIR / "catalog_metadata.parquet"

CATALOG_IMAGES_DIR = Path(
    os.environ.get("CATALOG_IMAGES_DIR", str(PROJECT_ROOT / "shopee-product-matching" / "train_images"))
)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
AGENT_MODEL = os.environ.get("AGENT_MODEL", "qwen/qwen3.6-27b")

DINOV3_MODEL_NAME = "facebook/dinov3-vitb16-pretrain-lvd1689m"
HF_TOKEN = os.environ.get("HF_TOKEN")

GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
GROUNDING_DINO_BOX_THRESHOLD = 0.35
GROUNDING_DINO_TEXT_THRESHOLD = 0.25

SAM_MODEL_ID = "facebook/sam-vit-base"

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
RERANK_POOL_MULTIPLIER = 8

DEVICE = os.environ.get("DEVICE", "cpu")

TOP_K = 5
