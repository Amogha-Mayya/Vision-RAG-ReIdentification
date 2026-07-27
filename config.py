"""
Central configuration — all paths and tunables live here so nothing
is hardcoded inside the pipeline modules.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).parent.resolve()

# --- data ---
GALLERY_DIR = ROOT_DIR / "data" / "gallery"   # point this at bounding_box_test (or a subset)
PROBE_DIR = ROOT_DIR / "data" / "probe"       # point this at query/ (optional, for CLI testing)

# --- persisted vector store (built once, loaded many times) ---
VECTOR_STORE_DIR = ROOT_DIR / "vector_store"
STORE_INDEX_FILES = {
    "upper": VECTOR_STORE_DIR / "upper.faiss",
    "lower": VECTOR_STORE_DIR / "lower.faiss",
    "full": VECTOR_STORE_DIR / "full.faiss",
}
STORE_META_FILE = VECTOR_STORE_DIR / "metadata.json"

# --- CLIP model (local, free, used for all embeddings) ---
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "openai"

# --- region crop ratios (upper/lower overlap slightly, tune if needed) ---
UPPER_CROP_RATIO = 0.55
LOWER_CROP_RATIO = 0.45

# --- junk identity filtering (Market-1501 style datasets) ---
JUNK_IDS = {"-1", "0000"}

# --- OpenAI usage (kept deliberately cheap) ---
OPENAI_CHAT_MODEL = "gpt-4o-mini"
USE_LLM_TITLES = os.environ.get("USE_LLM_TITLES", "false").lower() == "true"
TITLE_CACHE_FILE = VECTOR_STORE_DIR / "title_cache.json"

# --- retrieval ---
DEFAULT_TOP_K = 5
