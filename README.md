# Occlusion-Aware Person Re-ID — RAG-style Pipeline

A retrieval-augmented pipeline for person re-identification. Instead of
retrieving text chunks like a normal RAG app, it retrieves **body-region
vectors** (upper / lower / full) — so an occluded probe only ever
searches the region that's actually visible — then uses an LLM to
reason over the retrieved candidates' titles and re-rank them.

```
Extraction  →  Indexing (build once)  →  Retrieval  →  Generation
(region split   (FAISS vector store,      (region-      (title
 + CLIP embed)   saved to disk)            routed         generation +
                                            search)        title matching)
```

## Project layout

```
person_reid_rag/
├── config.py                      # all paths/constants in one place
├── requirements.txt
├── .env.example                   # copy to .env, add your OpenAI key
├── data/
│   ├── gallery/                   # <- put Market-1501 bounding_box_test images here
│   └── probe/                     # <- optional: put query/ images here for quick testing
├── vector_store/                  # created by the build script — the persisted index
├── src/
│   ├── extraction/
│   │   ├── region_split.py        # splits a person image into upper/lower/full crops
│   │   └── feature_extractor.py   # CLIP embeddings (free, local, singleton model)
│   ├── indexing/
│   │   ├── build_index.py         # walks gallery, embeds, builds FAISS indexes
│   │   └── store.py                # VectorStore: save()/load() so it's built ONCE
│   ├── generation/
│   │   ├── title_generator.py     # generates a short text "title" per region (cached)
│   │   └── reid_reasoner.py       # LLM re-ranks top-k candidates by title match
│   └── pipeline.py                # wires extraction -> retrieval -> generation together
├── app/
│   ├── server.py                  # FastAPI backend, loads the store ONCE at startup
│   └── static/                    # minimal HTML/CSS/JS UI (upload image, see results)
└── scripts/
    └── build_gallery_index.py     # run this once to build the vector store
```

## Why it's split into separate files (not one script)
- **`extraction/`** never talks to OpenAI — swap the CLIP model or region-split logic
  without touching anything else.
- **`indexing/`** is the only place that writes to disk / owns FAISS — the rest of the
  app just calls `VectorStore.load()`.
- **`generation/`** is the only place that calls OpenAI — easy to audit/cap cost, and
  easy to swap `gpt-4o-mini` for another model later.
- **`pipeline.py`** is the one place all three are wired together, used by both the
  FastAPI server and (if you want) a plain CLI script.
- **`app/`** is presentation only — it never contains business logic, so the same
  pipeline could later be reused behind a CLI, a Streamlit app, or a batch eval script.

## Setup

```bash
cd person_reid_rag
python -m venv venv && source venv/bin/activate      # optional but recommended
pip install -r requirements.txt --break-system-packages

cp .env.example .env
# edit .env and paste your OPENAI_API_KEY
```

## Get the data in place

You already have Market-1501 extracted with these folders:
`bounding_box_test`, `bounding_box_train`, `gt_bbox`, `gt_query`, `query`.

Map them like this:

| Market-1501 folder     | Use it as                              |
|-------------------------|-----------------------------------------|
| `bounding_box_test`     | **gallery** — copy (or symlink) into `data/gallery/` |
| `query`                 | **probes** — copy into `data/probe/` (optional, for CLI testing) |
| `bounding_box_train`, `gt_bbox`, `gt_query` | not used by this prototype |

```bash
# fastest option: symlink instead of copying gigabytes of files
ln -s /path/to/Market-1501/bounding_box_test/* data/gallery/
ln -s /path/to/Market-1501/query/* data/probe/
```

## Step 1 — Build the vector store (run once)

```bash
python scripts/build_gallery_index.py --gallery data/gallery --limit 300
```

- `--limit 300` indexes only the first 300 images — do this first to sanity-check
  everything works before indexing the full ~19,000-image gallery.
- Junk identities (`-1`, `0000`) are filtered out automatically.
- By default this uses **free zero-shot CLIP attribute titles** (no OpenAI calls at all).
  To use real LLM-generated captions instead (small cost, cached so it's never repeated),
  set `USE_LLM_TITLES=true` in `.env` before running this step.
- Output goes to `vector_store/` — `upper.faiss`, `lower.faiss`, `full.faiss`,
  `metadata.json`, and (if LLM titles were used) `title_cache.json`.

Re-run this script only when the gallery contents change. The running app never
rebuilds the index itself.

## Step 2 — Start the app

```bash
uvicorn app.server:app --reload --port 8000
```

Open **http://localhost:8000** in a browser. This loads the vector store into memory
**exactly once**, at startup (see the log line `[pipeline] loading vector store (one
time) ...`) — every search request after that just reads from RAM.

## Step 3 — Use the UI

1. Upload a probe image (use one from `data/probe/`, or crop a full-body image
   yourself to simulate occlusion — see below).
2. Select which region is actually **visible** in that probe: full body, upper only,
   or lower only.
3. Click Search. You'll see:
   - The top-k gallery candidates from that region's index only, with similarity
     score and title.
   - A short LLM re-ranking with a one-line reason per candidate ("Title Matching").

### Simulating occlusion (Market-1501 has no natural occlusion)
```python
from PIL import Image
img = Image.open("data/probe/0004_c1s6_016996_00.jpg")
w, h = img.size
img.crop((0, int(h * 0.45), w, h)).save("data/probe/occluded_lower_example.jpg")
```
Upload `occluded_lower_example.jpg` and select **"Lower body only"** in the UI.

## Cost control (you mentioned ~$3 budget)

| Stage | Cost |
|---|---|
| CLIP embeddings (extraction) | $0 — fully local |
| Zero-shot attribute titles (default) | $0 |
| LLM titles (`USE_LLM_TITLES=true`) | small, once per image, cached forever after |
| Title matching re-rank (every search) | tiny text-only call, few hundred tokens, `gpt-4o-mini` |

With the default settings (free titles, LLM only at the final re-rank step), you can
run **hundreds of searches** inside a $3 budget. If `OPENAI_API_KEY` isn't set at all,
the app still works end-to-end — it just shows the raw FAISS ranking with a note that
LLM re-ranking was skipped.

## Known limitations (be upfront about these)
- **No real gait.** Market-1501/Occluded-Duke are still-image datasets, not video —
  real gait needs CASIA-B/OU-MVLP + a model like GaitSet/OpenGait. Would slot in as a
  4th vector store (`gait.faiss`) alongside upper/lower/full.
- **Region split is a naive pixel crop** (top/bottom %), not a human-parsing model.
  Fine for a prototype; swap in SCHP (Self-Correction Human Parsing) for production.
- **No natural occlusion in Market-1501** — occlusion is simulated by cropping. Move to
  **Occluded-Duke** (1,110 IDs, ground-truth occluded/non-occluded splits) once this
  pipeline is validated, for a real evaluation.

## Extending toward a full evaluation
- Add an `eval/` script computing mAP / Rank-1 on Occluded-Duke's test split, comparing
  full-body-only retrieval vs. region-routed retrieval.
- Add a human-parsing model in `src/extraction/region_split.py` behind the same function
  signature — nothing downstream needs to change.
- Add a `gait/` extraction module once you have video clips, writing into a 4th FAISS
  index the same way `store.py` already handles upper/lower/full.
