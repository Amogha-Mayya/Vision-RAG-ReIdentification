"""
APP — FastAPI backend
=======================
Loads the ReIDPipeline (and therefore the vector store + CLIP model)
exactly ONCE when the server process starts. Every HTTP request after
that just calls pipeline.run_query() against what's already in RAM.

Run with:
    uvicorn app.server:app --reload --port 8000
then open http://localhost:8000 in a browser.
"""
import sys
import io
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.pipeline import ReIDPipeline

app = FastAPI(title="Occlusion-Aware Person Re-ID (RAG)")

# ---- singleton: built once at process startup, never again ----
pipeline: ReIDPipeline | None = None


@app.on_event("startup")
def load_pipeline_once():
    global pipeline
    pipeline = ReIDPipeline()


@app.get("/")
def serve_ui():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/api/search")
async def search(probe: UploadFile = File(...), region: str = Form(...), top_k: int = Form(5)):
    if region not in ("upper", "lower", "full"):
        return JSONResponse({"error": "region must be upper/lower/full"}, status_code=400)

    img_bytes = await probe.read()
    probe_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    result = pipeline.run_query(probe_img, region, top_k=top_k)

    # convert absolute gallery paths into URLs the browser can fetch
    for c in result["candidates"]:
        c["image_url"] = f"/api/gallery-image?path={c['path']}"

    return JSONResponse(result)


@app.get("/api/gallery-image")
def gallery_image(path: str):
    p = Path(path)
    if not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p)


app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
