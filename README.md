# Severity-Aware Multimodal Person Re-ID — RAG + Gait Fusion Pipeline

A retrieval-augmented pipeline for **occlusion-aware person re-identification** that combines **appearance**, **gait**, and **LLM reasoning**. Instead of relying solely on RGB appearance, the system automatically estimates **occlusion severity**, determines which body regions are reliable, retrieves candidates using both appearance and gait embeddings, and performs an interpretable LLM-based re-ranking.

```
Extraction  →  Indexing (build once)  →  Retrieval  →  Reasoning
(appearance,   (FAISS vector stores      (appearance +   (LLM fusion &
 gait,          persisted to disk)        gait search)    re-ranking)
 severity)
```

## Project Layout

```
severity_reid_rag/
├── config.py
├── requirements.txt
├── .env.example
├── data/
│   ├── gallery/
│   ├── probe/
│   ├── casia_b/
│   └── ou_mvlp/
├── vector_store/
│   ├── upper.faiss
│   ├── lower.faiss
│   ├── full.faiss
│   ├── gait.faiss
│   └── metadata.json
├── src/
│   ├── extraction/
│   │   ├── region_split.py
│   │   ├── appearance_encoder.py
│   │   ├── gait_encoder.py
│   │   └── severity_transformer.py
│   │
│   ├── indexing/
│   │   ├── build_index.py
│   │   └── store.py
│   │
│   ├── generation/
│   │   ├── title_generator.py
│   │   └── reid_reasoner.py
│   │
│   ├── fusion/
│   │   └── modality_fusion.py
│   │
│   └── pipeline.py
│
├── app/
│   ├── server.py
│   └── static/
│
└── scripts/
    └── build_gallery_index.py
```

## Overview

Traditional person Re-ID systems depend entirely on visual appearance, making them vulnerable to:

* Heavy occlusion
* Clothing changes
* Unknown visible body regions

This project introduces an **Occlusion Severity Transformer** that estimates which body regions are visible and how reliable they are. The system dynamically combines **appearance** and **gait** information before performing an interpretable LLM-based re-ranking.

---

## Pipeline

```
                   Query Video / Image
                           │
          ┌────────────────┴────────────────┐
          │                                 │
          ▼                                 ▼
 Occlusion Severity Transformer      CLIP Appearance Encoder
          │                                 │
          ▼                                 ▼
  Visible Regions & Severity      Appearance Embedding
          │
          ▼
      Gait Encoder
          │
          ▼
     Gait Embedding
          │
     ┌────┴───────────────┐
     ▼                    ▼
Appearance FAISS      Gait FAISS
     │                    │
     └──────────┬─────────┘
                ▼
      Top-K Candidate Retrieval
                │
                ▼
   Retrieve Candidate Descriptions
                │
                ▼
        LLM Fusion & Re-ranking
                │
                ▼
        Final Person Ranking
```

---

## Key Components

### Appearance Encoder

* Extracts upper, lower and full-body embeddings using CLIP/OpenCLIP.
* Stores embeddings in dedicated FAISS indexes.
* Provides robust appearance-based retrieval.

---

### Occlusion Severity Transformer

Predicts:

* Visible body regions
* Occlusion severity
* Confidence scores

Example output:

```
Upper Body : 92% Occluded
Middle Body: 18% Occluded
Lower Body : 5% Occluded
```

These predictions determine how much the system should trust appearance features.

---

### Gait Encoder

Learns clothing-invariant gait embeddings from walking sequences.

Unlike appearance, gait remains relatively stable even when:

* Clothes change
* Illumination varies
* Cameras differ

Each gallery identity therefore stores:

* Upper-body embedding
* Lower-body embedding
* Full-body embedding
* Gait embedding

---

### Multimodal Retrieval

Instead of searching a single vector database, the system performs retrieval over multiple modalities.

Appearance retrieval:

* Upper
* Lower
* Full

Gait retrieval:

* Walking signature

Candidates from both searches are merged before the reasoning stage.

---

### LLM Re-ranking

The LLM receives:

* Occlusion severity
* Appearance similarities
* Gait similarities
* Candidate descriptions

Rather than applying fixed fusion weights, it reasons about which modality should be trusted for the current query.

Example:

> Probe has 88% upper-body occlusion. Appearance information is unreliable, while gait similarity remains high. Candidate 2 is therefore ranked above Candidate 1 despite a slightly lower appearance similarity.

This provides both improved interpretability and explainable retrieval decisions.

---

## Datasets

| Dataset           | Purpose                              |
| ----------------- | ------------------------------------ |
| CASIA-B           | Occlusion estimation & gait learning |
| OU-MVLP           | Large-scale gait evaluation          |
| Market-1501       | Appearance-based Re-ID               |
| Occluded-DukeMTMC | Occluded person Re-ID evaluation     |

---

## Why This Architecture?

Unlike traditional Re-ID pipelines, this system:

* Automatically estimates visible body regions.
* Uses occlusion severity instead of manual region selection.
* Combines appearance and gait features.
* Dynamically adapts modality importance.
* Produces interpretable rankings through LLM reasoning.

---

## Future Work

* Human parsing instead of simple body-region splitting.
* Temporal transformers for video-based gait.
* Adaptive learned modality fusion.
* Cross-domain person Re-ID.
* Benchmark evaluation on Occluded-Duke and MSMT17.

---

## Technologies

* PyTorch
* CLIP / OpenCLIP
* Vision Transformers
* FAISS
* FastAPI
* Large Language Models
* Python

---

## Research Contribution

This work proposes a **severity-aware multimodal person re-identification framework** where an occlusion estimation transformer guides the fusion of appearance and gait representations. Retrieved candidates are further refined using LLM-based semantic reasoning, enabling both robust retrieval under severe occlusion and interpretable ranking decisions. The framework combines occlusion estimation, multimodal retrieval, and explainable LLM reasoning into a unified RAG-inspired architecture.
