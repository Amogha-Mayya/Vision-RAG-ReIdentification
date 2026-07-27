"""
Run this ONCE before starting the app (and again only when the
gallery folder contents change):

    python scripts/build_gallery_index.py --gallery data/gallery --limit 300

This writes the vector store to vector_store/ on disk. The FastAPI
app (app/server.py) loads that saved store at startup and never
rebuilds it — safe to stop/start the server as many times as you want
without re-paying any embedding or (optional) LLM-captioning cost.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.indexing.build_index import build_gallery_index
import config
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery", default=str(config.GALLERY_DIR),
                         help="folder of gallery person-crop images, e.g. Market-1501's bounding_box_test")
    parser.add_argument("--limit", type=int, default=None,
                         help="only index the first N images — use this for a fast first test run")
    parser.add_argument("--keep-junk", action="store_true",
                         help="don't filter out Market-1501 junk IDs (-1, 0000)")
    args = parser.parse_args()

    build_gallery_index(args.gallery, limit=args.limit, exclude_junk=not args.keep_junk)
    print("\nDone. Start the app with:\n  uvicorn app.server:app --reload --port 8000")
