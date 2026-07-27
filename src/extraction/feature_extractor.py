"""
EXTRACTION STAGE — Embeddings
==============================
Wraps CLIP as a singleton so the model is loaded into memory exactly
ONCE per process (index building OR the running server), never
per-image and never per-query. All embeddings are free (local, no API
cost) — the only paid calls in this whole project happen in
src/generation/, and only there.
"""
import sys
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
import open_clip
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config


class _ClipSingleton:
    _instance = None

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[feature_extractor] loading CLIP {config.CLIP_MODEL_NAME} on {self.device} ...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            config.CLIP_MODEL_NAME, pretrained=config.CLIP_PRETRAINED
        )
        self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(config.CLIP_MODEL_NAME)
        print("[feature_extractor] CLIP ready.")

    @classmethod
    def get(cls) -> "_ClipSingleton":
        if cls._instance is None:
            cls._instance = _ClipSingleton()
        return cls._instance


def embed_image(pil_img: Image.Image) -> np.ndarray:
    clip = _ClipSingleton.get()
    with torch.no_grad():
        img_t = clip.preprocess(pil_img.convert("RGB")).unsqueeze(0).to(clip.device)
        feat = clip.model.encode_image(img_t)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().astype("float32")[0]


def embed_text(text: str) -> np.ndarray:
    clip = _ClipSingleton.get()
    with torch.no_grad():
        tok = clip.tokenizer([text]).to(clip.device)
        feat = clip.model.encode_text(tok)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().astype("float32")[0]


_COLOR_PROMPTS = [
    "black clothing", "white clothing", "red clothing", "blue clothing",
    "gray clothing", "dark clothing", "colorful clothing", "green clothing",
]


@lru_cache(maxsize=1)
def _color_prompt_embeddings() -> np.ndarray:
    return np.stack([embed_text(p) for p in _COLOR_PROMPTS])


def guess_attribute(region_img: Image.Image) -> str:
    """Zero-shot CLIP attribute tag — free alternative to an LLM caption."""
    img_emb = embed_image(region_img)
    sims = _color_prompt_embeddings() @ img_emb
    return _COLOR_PROMPTS[int(np.argmax(sims))]
