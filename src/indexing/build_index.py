"""
INDEXING STAGE — Build the gallery vector store (run ONCE)
=============================================================
Walks the gallery folder, splits every image into regions, embeds
each region with CLIP, generates a title for each region, and writes
everything into a VectorStore that gets saved to disk. After this
runs, the server just loads the saved store — this function is never
called again during normal query serving.
"""
import sys
import glob
import os
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config
from src.extraction.region_split import split_regions
from src.extraction.feature_extractor import embed_image
from src.generation.title_generator import generate_title
from src.indexing.store import VectorStore, REGIONS


def build_gallery_index(gallery_dir: str, limit: int | None = None, exclude_junk: bool = True):
    files = sorted(glob.glob(os.path.join(gallery_dir, "*.jpg")) +
                    glob.glob(os.path.join(gallery_dir, "*.png")))
    if exclude_junk:
        files = [f for f in files if os.path.basename(f).split("_")[0] not in config.JUNK_IDS]
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit(f"No usable images found in {gallery_dir}")

    print(f"[build_index] indexing {len(files)} gallery images from {gallery_dir}")

    vectors = {r: [] for r in REGIONS}
    meta = {r: [] for r in REGIONS}

    for i, filepath in enumerate(files):
        pid = os.path.basename(filepath).split("_")[0]
        img = Image.open(filepath).convert("RGB")
        regions = split_regions(img)
        for region_name, region_img in regions.items():
            emb = embed_image(region_img)
            title = generate_title(region_img, region_name, filepath)
            vectors[region_name].append(emb)
            meta[region_name].append({"pid": pid, "path": filepath, "title": title})
        if (i + 1) % 50 == 0 or (i + 1) == len(files):
            print(f"  ... {i + 1}/{len(files)} done")

    store = VectorStore()
    for region in REGIONS:
        if vectors[region]:
            store.add_vectors(region, np.stack(vectors[region]), meta[region])
    store.save()
    return store


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery", default=str(config.GALLERY_DIR))
    parser.add_argument("--limit", type=int, default=None,
                         help="only index the first N images (useful for a quick test run)")
    parser.add_argument("--keep-junk", action="store_true",
                         help="don't filter out Market-1501 junk IDs (-1, 0000)")
    args = parser.parse_args()
    build_gallery_index(args.gallery, limit=args.limit, exclude_junk=not args.keep_junk)
