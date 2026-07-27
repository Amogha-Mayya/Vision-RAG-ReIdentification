"""
INDEXING STAGE — Persistent Vector Store
==========================================
Three FAISS indexes (upper / lower / full) plus a metadata sidecar
file. This is the piece that makes "don't reload for every query"
possible:

  - scripts/build_gallery_index.py builds this ONCE and calls
    VectorStore.save() to write it to disk (config.VECTOR_STORE_DIR).
  - src/pipeline.py calls VectorStore.load() ONCE, at process startup
    (e.g. when the FastAPI server boots), and keeps it in memory as a
    singleton for the lifetime of the process. Every query just reads
    from the already-loaded indexes — no rebuilding, no re-reading
    gallery images.
"""
import json
import sys
from pathlib import Path

import numpy as np
import faiss

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config

REGIONS = ("upper", "lower", "full")


class VectorStore:
    def __init__(self):
        self.indexes: dict[str, faiss.Index] = {}
        self.meta: dict[str, list] = {r: [] for r in REGIONS}

    # ---------- building (used only by the build script) ----------
    def add_vectors(self, region: str, vectors: np.ndarray, meta_rows: list):
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)  # cosine similarity (vectors are L2-normalized)
        index.add(vectors)
        self.indexes[region] = index
        self.meta[region] = meta_rows

    def save(self):
        config.VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
        for region in REGIONS:
            if region in self.indexes:
                faiss.write_index(self.indexes[region], str(config.STORE_INDEX_FILES[region]))
        with open(config.STORE_META_FILE, "w") as f:
            json.dump(self.meta, f)
        print(f"[store] saved vector store to {config.VECTOR_STORE_DIR}")

    # ---------- loading (used by the running app / pipeline) ----------
    @classmethod
    def load(cls) -> "VectorStore":
        store = cls()
        if not config.STORE_META_FILE.exists():
            raise FileNotFoundError(
                "No vector store found. Run scripts/build_gallery_index.py first "
                f"(expected metadata at {config.STORE_META_FILE})."
            )
        with open(config.STORE_META_FILE, "r") as f:
            store.meta = json.load(f)
        for region in REGIONS:
            path = config.STORE_INDEX_FILES[region]
            if path.exists():
                store.indexes[region] = faiss.read_index(str(path))
        print(f"[store] loaded vector store from {config.VECTOR_STORE_DIR} "
              f"({', '.join(f'{r}:{len(store.meta[r])}' for r in REGIONS)})")
        return store

    # ---------- querying ----------
    def search(self, region: str, query_vec: np.ndarray, k: int) -> list[dict]:
        if region not in self.indexes:
            raise ValueError(f"No index built for region '{region}'")
        D, I = self.indexes[region].search(query_vec.reshape(1, -1), k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx == -1:
                continue
            row = self.meta[region][idx]
            results.append({**row, "score": float(score)})
        return results
