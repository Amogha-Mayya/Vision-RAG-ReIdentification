"""
GENERATION STAGE (2/2) — Title Matching (query-time re-ranking)
=================================================================
This is the classic "generation grounded in retrieved context" step
of a RAG pipeline, applied to Re-ID: we don't ask the LLM to look at
raw pixels again (expensive, and unnecessary — CLIP already did the
visual matching). Instead we hand it the SHORT TEXT TITLES of the
top-k retrieved candidates plus their similarity scores, and ask it
to reason about which is most likely the same identity and why.

This runs exactly ONCE per user query (not per gallery image), so
even with a large gallery the cost stays tiny — a few hundred tokens
of text, no images, no vision billing at this stage.
"""
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config


def title_match(region: str, probe_title: str, candidates: list[dict]) -> str:
    """
    candidates: list of {"pid", "score", "title"} from the vector store search.
    Returns LLM-written ranked explanation as plain text.
    Falls back to a simple deterministic message if no API key is set,
    so the app still works end-to-end with $0 spent.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        lines = [f"{i+1}. ID {c['pid']} — score {c['score']:.3f} — {c['title']}"
                  for i, c in enumerate(candidates)]
        return ("(OPENAI_API_KEY not set — showing raw vector-similarity ranking, "
                 "no LLM reasoning applied)\n" + "\n".join(lines))

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    cand_lines = "\n".join(
        f"- id={c['pid']} | similarity={c['score']:.3f} | title=\"{c['title']}\""
        for c in candidates
    )
    prompt = (
        f"A person is only visible in their {region} body region.\n"
        f"Probe description: \"{probe_title}\"\n\n"
        f"Retrieved candidates from the {region}-body vector index, most similar first:\n"
        f"{cand_lines}\n\n"
        "Re-rank these candidates by how likely each is the SAME identity as the probe, "
        "combining the similarity score with how well the title descriptions match. "
        "Respond as a numbered list, most likely first, each line: "
        "\"id — one short reason (<12 words)\". No other text."
    )

    resp = client.chat.completions.create(
        model=config.OPENAI_CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=220,
        temperature=0,
    )
    return resp.choices[0].message.content.strip()
