"""
EXTRACTION STAGE — Region Decomposition
========================================
This is the "chunking" step of this RAG pipeline: instead of splitting
text into chunks, we split a person image into body REGIONS
(upper / lower / full). Each region is later embedded and indexed
separately, which is what makes occlusion-aware retrieval possible —
if only the lower body is visible in a probe, we only ever need to
have generated and searched the lower-body region.

This is a simple pixel-coordinate crop, good enough for a prototype.
Swap in a human-parsing model (e.g. SCHP) here for production-grade
region masks — the rest of the pipeline doesn't need to change.
"""
from PIL import Image
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config


def split_regions(pil_img: Image.Image) -> dict:
    """Return {'upper': PIL.Image, 'lower': PIL.Image, 'full': PIL.Image}"""
    w, h = pil_img.size
    upper = pil_img.crop((0, 0, w, int(h * config.UPPER_CROP_RATIO)))
    lower = pil_img.crop((0, int(h * config.LOWER_CROP_RATIO), w, h))
    full = pil_img
    return {"upper": upper, "lower": lower, "full": full}


def region_for_visibility(pil_img: Image.Image, visible_region: str) -> Image.Image:
    """
    Given a probe image and which region is actually visible
    (as reported by the user / an occlusion detector), return just
    that crop. This is what gets embedded and searched against —
    NOT the full image — since the rest may be occluded/garbage.
    """
    assert visible_region in ("upper", "lower", "full")
    return split_regions(pil_img)[visible_region]
