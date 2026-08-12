import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline import config, orchestrator  # noqa: E402

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    orchestrator.load_models()
    yield


app = FastAPI(title="Text+Image Product Search API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/images/{image_name}")
def get_catalog_image(image_name: str):
    # os.path.basename strips any directory components so image_name can't
    # be used to escape CATALOG_IMAGES_DIR (path traversal).
    safe_name = os.path.basename(image_name)
    image_path = config.CATALOG_IMAGES_DIR / safe_name
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(image_path)


@app.post("/search")
async def search(image: UploadFile = File(...), text: str | None = Form(default=None), top_k: int = Form(default=5)):
    contents = await image.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Image exceeds max upload size (10MB).")

    try:
        pil_image = Image.open(io.BytesIO(contents))
        pil_image.load()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    result = orchestrator.run_query(text, pil_image, top_k=top_k)
    return result
