"""
GENERATION STAGE (1/2) — Title Generation
===========================================
For every gallery region (upper/lower/full crop) we generate a short
human-readable "title" — a one-line semantic description like
"dark jacket, upper body" — which gets stored as metadata next to the
vector, and shown in the UI, and used later during Title Matching.

Two modes, controlled by config.USE_LLM_TITLES:

  - FREE (default): builds the title from the CLIP zero-shot attribute
    guess, e.g. "dark clothing (upper body)". No API cost at all.

  - LLM (opt-in, costs a little): sends the small region crop to
    gpt-4o-mini vision and asks for a short caption. Results are
    CACHED to disk (title_cache.json) keyed by file path + region, so
    re-running index building never re-pays for the same image twice.

Titles are only ever generated once per gallery image during
index building — never regenerated at query time.
"""
import os
import sys
import json
import base64
import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config
from src.extraction.feature_extractor import guess_attribute

_cache: dict = {}
_cache_loaded = False


def _load_cache():
    global _cache, _cache_loaded
    if _cache_loaded:
        return
    if config.TITLE_CACHE_FILE.exists():
        with open(config.TITLE_CACHE_FILE, "r") as f:
            _cache = json.load(f)
    _cache_loaded = True


def _save_cache():
    config.VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.TITLE_CACHE_FILE, "w") as f:
        json.dump(_cache, f, indent=2)


def _cache_key(image_path: str, region: str) -> str:
    return hashlib.md5(f"{image_path}:{region}".encode()).hexdigest()


def _image_to_data_url(pil_img: Image.Image, max_side: int = 128) -> str:
    img = pil_img.copy()
    img.thumbnail((max_side, max_side))
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=70)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def _llm_caption(pil_img: Image.Image, region: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    data_url = _image_to_data_url(pil_img)
    resp = client.chat.completions.create(
        model=config.OPENAI_CHAT_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": (
                    f"This is the {region} body region of a person, cropped from a "
                    "surveillance image. In under 10 words, describe visible clothing "
                    "color/type and any carried items. No preamble."
                )},
                {"type": "image_url", "image_url": {"url": data_url, "detail": "low"}},
            ],
        }],
        max_tokens=30,
        temperature=0,
    )
    return resp.choices[0].message.content.strip()


def generate_title(pil_region_img: Image.Image, region: str, image_path: str) -> str:
    """
    Returns a short text title for this region. Cached to disk when
    USE_LLM_TITLES is on, so identical (path, region) pairs are never
    re-billed on repeated index builds.
    """
    if not config.USE_LLM_TITLES:
        attribute = guess_attribute(pil_region_img)
        return f"{attribute} ({region} body)"

    _load_cache()
    key = _cache_key(image_path, region)
    if key in _cache:
        return _cache[key]

    title = _llm_caption(pil_region_img, region)
    _cache[key] = title
    _save_cache()
    return title
