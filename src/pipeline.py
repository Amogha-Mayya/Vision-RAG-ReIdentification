"""
PIPELINE — ties Extraction -> Retrieval -> Generation together.

Instantiate ReIDPipeline ONCE (the FastAPI server does this at
startup). The vector store and CLIP model are both loaded a single
time inside __init__; run_query() below never reloads anything from
disk, it only ever reads from what's already in memory.
"""
import sys
from pathlib import Path

from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.extraction.region_split import region_for_visibility
from src.extraction.feature_extractor import embed_image, guess_attribute
from src.indexing.store import VectorStore
from src.generation.reid_reasoner import title_match


class ReIDPipeline:
    def __init__(self):
        print("[pipeline] loading vector store (one time) ...")
        self.store = VectorStore.load()  # <-- loaded ONCE, kept in memory
        print("[pipeline] ready.")

    def run_query(self, probe_image: Image.Image, visible_region: str, top_k: int = None) -> dict:
        top_k = top_k or config.DEFAULT_TOP_K
        assert visible_region in ("upper", "lower", "full")

        region_img = region_for_visibility(probe_image, visible_region)
        probe_vec = embed_image(region_img)
        probe_attr = guess_attribute(region_img)
        probe_title = f"{probe_attr} ({visible_region} body, occluded elsewhere)"

        candidates = self.store.search(visible_region, probe_vec, k=top_k)
        reasoning = title_match(visible_region, probe_title, candidates)

        return {
            "region_used": visible_region,
            "probe_title": probe_title,
            "candidates": candidates,
            "llm_reasoning": reasoning,
        }
