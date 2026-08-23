# Text + Image Product Search

Give it a photo and a sentence — "I need this type of cup and mug", "do you
have similar products?", "this watch but in red" — and it finds visually
matching products from a catalog. Text and image are handled by different
models, each doing only the one job it's good at, chained into a single
pipeline: **LangChain (Groq LLM) → Grounding DINO → SAM → DINOv3 → FAISS →
CLIP re-rank.**

![demo](assets/demo.gif)

---

## 1. The intuition, in plain language

Say you upload a photo of a person and type: *"give me a shoe like the one
he's wearing."*

A single "similarity search" model can't do this well on its own. If you
just embed the *whole photo* and search a catalog for visually similar
images, you get back... other photos of people, not shoes. The model has no
way to know you only care about one small region of the image.

So the pipeline breaks the problem into the steps a human would actually
follow:

1. **Read the sentence, ignore the pixels.** A language model looks *only*
   at the text and decides: did the user name a specific object ("shoe"), or
   are they just waving at the whole image ("do you have similar
   products?")? It never sees the photo — that split is deliberate (see
   §3).
2. **If an object was named, find it in the photo.** An open-vocabulary
   detector takes the text ("shoe") and the image together and draws a box
   around the matching region — without ever having been trained on
   "shoe" specifically. This is *zero-shot* detection.
3. **Cut it out.** A segmentation model turns that rough box into a precise,
   background-removed cutout of just the shoe — so the next step isn't
   distracted by the rest of the photo (the person, the background, other
   objects).
4. **Describe the cutout as a vector.** A self-supervised vision model
   turns that cropped image into a single numeric fingerprint (an
   embedding) that captures its visual essence — shape, texture, style.
5. **Find its neighbors.** That fingerprint is compared against
   pre-computed fingerprints of every product in the catalog, and the
   closest matches (by cosine similarity) come back as recommendations.
6. **(Optional) Adjust for a requested change.** If the user asked for
   something the image *doesn't* show — "but in red" — a sixth step widens
   the candidate pool and re-scores it against that specific request before
   settling on a final answer. More on why this needs its own step in §7.

Five different neural networks, each responsible for exactly one of these
judgments, wired together by plain Python control flow. No single model
does everything, and that's the point — it's easier to reason about, debug,
and fix than one giant end-to-end model would be.


## 2. Architecture at a glance

```
                        ┌─────────────────────┐
   user text  ───────►  │   LangChain + Groq   │   text ONLY, never sees
   (optional)           │   (ChatGroq + Qwen)  │   the image
                        └──────────┬───────────┘
                                   │  ProductIntent
                                   │  { mentions_product, objects, attributes }
                                   ▼
                    ┌──────────────┴───────────────┐
                    │  mentions_product == False?  │
                    └──────────────┬───────────────┘
                        yes ◄───────┴───────► no
                        │                     │
                        ▼                     ▼
              ┌───────────────────┐   ┌─────────────────────┐
              │  whole image  ───►│   │   Grounding DINO     │  image + text
              │  DINOv3 embed     │   │  (zero-shot detect)  │  ──► boxes
              │  FAISS search     │   └──────────┬───────────┘
              └─────────┬─────────┘              ▼
                        │             ┌─────────────────────┐
                        │             │   SAM (box-prompted) │  image + boxes
                        │             │   alpha-mask cutout  │  ──► cutouts
                        │             └──────────┬───────────┘
                        │                        ▼
                        │             ┌─────────────────────┐
                        │             │  DINOv3 embed each   │
                        │             │  cutout + FAISS      │
                        │             └──────────┬───────────┘
                        │                        │
                        │           attributes present? ──► CLIP re-rank
                        │                        │           (§7)
                        ▼                        ▼
                    ┌───────────────────────────────┐
                    │   ranked product results       │
                    │   + cutout previews + logs      │
                    └───────────────────────────────┘
```

Every model above is *frozen* — pretrained, inference-only, zero
fine-tuning. The only thing this project builds is the **orchestration**
between them.


## 3. Why text and image are deliberately kept apart

The LLM step (`llm_extractor.py`) never receives the uploaded image — only
the user's sentence. This wasn't an implementation shortcut, it's the
actual design:

- The LLM's *only* job is language understanding: "did the user name an
  object, and did they ask for a change?" That's a text-classification
  problem. Feeding it the image too would mean paying for (and debugging)
  vision capability in a place that doesn't need it.
- Object *localization* is Grounding DINO's job, specifically because it's
  trained for open-vocabulary grounding — matching a text phrase to a region
  of an image. That's a different, harder problem than "does this text
  mention an object," and a dedicated model does it better than an LLM
  would.
- This separation is also why the system degrades gracefully: if the LLM
  call fails or the user sends no text at all, the pipeline still works —
  it just falls back to whole-image search (§5). A tangled text+image model
  wouldn't fail this cleanly.


## 4. The five models, and why each one specifically

| Stage | Model | Why this one |
|---|---|---|
| Intent classification | `qwen/qwen3.6-27b` via **Groq** (LangChain `ChatGroq`) | Fast, cheap, structured-output-capable text LLM. Only needs to read a sentence and emit JSON — doesn't need to be huge. |
| Object detection | **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`) | *Zero-shot* / open-vocabulary: detects whatever noun phrase you give it at inference time, no retraining per object class. Essential here because the catalog's object vocabulary (shoe, cup, mug, sandal, watch, ...) is open-ended. |
| Segmentation | **SAM** (`facebook/sam-vit-base`) | Turns a rough bounding box into a precise, pixel-accurate object mask. Box-prompted, so it plugs directly into Grounding DINO's output with no extra training. |
| Visual embedding | **DINOv3** (`facebook/dinov3-vitb16-pretrain-lvd1689m`) | Self-supervised vision transformer; used purely as a frozen feature extractor. Produces embeddings that cluster by visual similarity without ever having seen a classification label — exactly what's needed for "find things that look like this." |
| Similarity search | **FAISS** (`IndexFlatIP`) | Exact (not approximate) cosine-similarity search over L2-normalized DINOv3 vectors. Exact search is affordable at this catalog's scale (~34K products); no need for the complexity of an approximate index. |
| Attribute re-rank | **CLIP** (`openai/clip-vit-base-patch32`) | Zero-shot image-text matching, used to answer "does this candidate look red?" for each of a wide pool of candidates — see §7 for why this is a separate step from DINOv3 similarity. |

Everything above is loaded once at process startup (`orchestrator.load_models()`,
called from FastAPI's `lifespan` hook) and kept in memory — no per-request
model loading.


## 5. The two decision points in the workflow

### Decision 1 — does the user's text name a product?

This is answered by the LLM as an explicit boolean flag
(`mentions_product`), not inferred implicitly from "did it return an empty
list." Making it an explicit field means the decision is loggable and
debuggable on its own, instead of being buried inside a side effect of
another field.

- **`mentions_product = True`** (e.g. "I need a shoe like this") → run
  Grounding DINO → SAM → per-object DINOv3+FAISS.
- **`mentions_product = False`** (e.g. "do you have similar products,
  please suggest me?", or no text at all) → skip detection and segmentation
  entirely; embed the *whole* uploaded image with DINOv3 and search FAISS
  directly.

There's also a *safety-net* fallback: even when `mentions_product = True`,
if Grounding DINO fails to actually find the named object in the image, the
pipeline still falls back to whole-image search rather than returning
nothing. Same for an empty/missing text field. The system always tries to
return *something* useful rather than failing outward.

### Decision 2 — did the user ask for a visual change vs. the image?

Handled by a second field, `attributes` (e.g. `{"color": "red"}`), decoupled
from `objects`. This is the composed-image-retrieval branch — see §7.


## 6. Project layout

```
sam_one_with_grounding_dino/
├── src/pipeline/
│   ├── config.py            # paths, env vars, model ids, thresholds
│   ├── llm_extractor.py     # LangChain + Groq: ProductIntent classification
│   ├── detector.py          # Grounding DINO wrapper (zero-shot detection)
│   ├── segmenter.py         # SAM wrapper (box-prompted, alpha-mask cutouts)
│   ├── encoder.py           # DINOv3 wrapper (frozen embeddings)
│   ├── indexing.py          # FAISS index + catalog metadata loaders
│   ├── search.py            # embed query -> FAISS search -> ranked rows
│   ├── attribute_matcher.py # CLIP zero-shot attribute scorer (§7)
│   └── orchestrator.py      # ties everything together, logs every stage
├── backend/
│   └── main.py               # FastAPI: POST /search, GET /images/{name}
├── frontend/
│   └── app.py                 # Streamlit UI
├── artifacts/                 # pre-built FAISS index + catalog metadata
│                               # (copied from an earlier DINOv3 product-
│                               #  search project; regenerable, git-ignored)
├── shopee-product-matching/    # Shopee Product Matching dataset (catalog
│                               # source images; ~1.9GB, git-ignored)
└── requirements.txt
```

Two design docs sit alongside this README for anyone who wants the deeper
reasoning: `understanding.txt` (the original architecture plan) and
`composed_image_retrieval_problem.txt` +
`retrieve_rerank_implementation_plan.txt` (the §7 problem/solution write-up).


## 7. The hard case: "this watch, but in red"

### The problem

DINOv3 (like any single-vector embedding model — CLIP, ResNet, etc.)
encodes shape, category, *and* color into **one** entangled vector.
Cosine similarity over that vector rewards matching all of it at once. So a
query embedding of a **green** watch will rank other green watches highest
— even if a red watch is a better shape/style match — because nothing in a
plain DINOv3→FAISS pipeline lets the word "red" touch the embedding at all.

This has a name in the research literature: **Composed Image Retrieval
(CIR)** — a.k.a. attribute-conditioned / text-guided image retrieval. The
query is a *pair* (reference image, modification text), and the correct
result keeps everything about the reference **except** the attribute the
text asks to change.

### The solution implemented here: retrieve broad, then re-rank

Rather than training a dedicated composed-retrieval model (which needs a
labeled dataset of `(image, modification text, target image)` triplets that
doesn't exist for this catalog), the pipeline splits "visually similar" and
"matches the requested attribute" into two independent signals and combines
them:

1. The LLM step already flags `attributes = {"color": "red"}` separately
   from `objects = ["watch"]`.
2. Instead of asking FAISS for exactly `top_k` results, the pipeline asks
   for a much wider pool (`top_k * RERANK_POOL_MULTIPLIER`, default 8× → 40
   candidates for `top_k=5`). This is deliberate: some correct-color
   matches would be shape-ranked below the cutoff if we only looked at the
   top 5.
3. Each of those ~40 candidates is scored by **CLIP**, zero-shot, on
   whether it looks like `"a red watch"` versus a neutral baseline caption
   `"a watch"` for that *same* image — softmax between the two captions
   turns it into a stable relative score in `[0, 1]`, rather than an
   uncalibrated raw similarity number.
4. Final ranking = `visual_similarity (DINOv3/FAISS) × attribute_score
   (CLIP)`, and only the top `top_k` survive.

No new training data, no fine-tuning — it reuses every model already in
the stack plus one small, cheap CLIP model bolted on as a post-processing
stage. When no attribute is requested, this stage is skipped entirely and
the original DINOv3→FAISS path runs untouched, at zero extra cost.

### Why not just fix it at the embedding step?

Because DINOv3's embedding is frozen and general-purpose — it wasn't
trained to disentangle "shape" from "color," and re-training it to do so
would need exactly the kind of labeled triplet data this project doesn't
have. Re-ranking with a *second*, independently-reasoned model is the
practical fix that doesn't require any new data collection. If attribute
queries become common enough that this heuristic's accuracy is a real
complaint, the natural upgrade path is a purpose-built zero-shot composed
retrieval model (Pic2Word, SEARLE, MagicLens) — see
`composed_image_retrieval_problem.txt` for that longer discussion.


## 8. Request lifecycle, step by step

```
POST /search  (multipart: image file, optional text, optional top_k)
   │
   ▼
1. Validate + decode the uploaded image (reject >10MB or unreadable files)
   │
   ▼
2. orchestrator.run_query(text, image, top_k)
   │
   ├─ text empty? ────────────────────────────► whole-image DINOv3+FAISS
   │
   ├─ classify_intent(text) via Groq LLM
   │     → mentions_product? objects? attributes?
   │
   ├─ mentions_product == False? ─────────────► whole-image DINOv3+FAISS
   │
   ├─ Grounding DINO detect(image, objects)
   │     → no detections? ─────────────────────► whole-image DINOv3+FAISS
   │
   ├─ SAM segment(image, boxes) → alpha-masked cutouts
   │
   ├─ for each (detection, cutout):
   │     flatten cutout onto white background (DINOv3 needs RGB, not RGBA)
   │     attributes present?
   │        yes → FAISS top_k*8 → CLIP re-rank → final top_k
   │        no  → FAISS top_k directly
   │     attach base64-encoded cutout PNG for the UI to render
   │
   ▼
3. Return { mode, objects: [{ label, box, score, cutout_image_base64,
            results: [{ rank, title, image, similarity, ... }] }] }
```

Every stage prints a `[pipeline] ...` line as it runs (model loading, the
LLM's flag decision, detection counts, SAM cutout counts, per-object match
counts) — run the backend in the foreground to watch a request move through
the whole system live.


## 9. Setup and running it

**Requirements**

```bash
pip install -r requirements.txt
```

**Environment variables** (`.env`)

| Variable | Needed for | Notes |
|---|---|---|
| `GROQ_API_KEY` | LangChain intent classification | [console.groq.com](https://console.groq.com) |
| `AGENT_MODEL` | which Groq-hosted model to use | e.g. `qwen/qwen3.6-27b` |
| `HF_TOKEN` | loading DINOv3 | DINOv3 is a **gated** model on Hugging Face — request access, then generate a token |
| `CATALOG_IMAGES_DIR` | (optional) override | defaults to `./shopee-product-matching/train_images` |

Never commit `.env` — it's already in `.gitignore`. If a token or key is
ever pasted into a terminal, chat log, or shared screen, treat it as
compromised and rotate it immediately, even if the exposure looks harmless.

**Run the backend**

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

First startup loads five models (DINOv3, Grounding DINO, SAM, CLIP, plus
the FAISS catalog) — this can take a couple of minutes, especially the
first time weights are downloaded. Let it finish; don't Ctrl-C mid-load, or
you'll leave a stuck file lock behind for the next attempt to trip over.

**Run the frontend**

```bash
streamlit run frontend/app.py
```

**Try it**

- *"I need a shoe like this"* + a photo → detection + segmentation +
  per-object results.
- *"do you have similar products, please suggest me?"* + a photo → direct
  whole-image search, no detection at all.
- *"this type of watch but in red color"* + a photo → detection +
  segmentation + widened-pool CLIP re-rank for the color.


## 10. What this project deliberately does *not* do

- No fine-tuning anywhere — every model is used frozen, off the shelf.
- No training data was collected or labeled for the composed-retrieval
  (§7) feature; it's solved via re-ranking specifically *because* that
  avoids needing any.
- No approximate FAISS index (no IVF/HNSW) — exact search is affordable at
  this catalog's size, so the added complexity isn't justified yet.
- No auth on the API — fine for local/demo use, would need adding before
  any public deployment.
