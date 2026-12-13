import hashlib
import json
import math
from pathlib import Path

from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BASE = Path(__file__).parent
CACHE = BASE / "policy_cache.json"
_model = None
_index = None


def chunk_text(text, max_words=60):
    """Group whole paragraphs into chunks of up to max_words words."""
    chunks, current = [], []
    for paragraph in filter(None, (p.strip() for p in text.split("\n\n"))):
        if current and len(" ".join(current + [paragraph]).split()) > max_words:
            chunks.append("\n\n".join(current))
            current = []
        current.append(paragraph)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _get_model():
    global _model
    if _model is None:
        _model = TextEmbedding(model_name=MODEL_NAME)
    return _model


def build_index():
    """Embed only chunks whose hash is not already cached."""
    global _index
    if _index is not None:
        return _index
    chunks = []
    for path in sorted((BASE / "policies").glob("*.txt")):
        for i, text in enumerate(chunk_text(path.read_text()), 1):
            key = hashlib.sha256((MODEL_NAME + text).encode()).hexdigest()
            chunks.append({"id": f"{path.name}#{i}", "text": text, "key": key})

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    new = [c for c in chunks if c["key"] not in cache]
    if new:
        for c, vector in zip(new, _get_model().embed([c["text"] for c in new])):
            cache[c["key"]] = [float(x) for x in vector]
        CACHE.write_text(json.dumps(cache))
    print(f"Policy index: {len(new)} chunks embedded, "
          f"{len(chunks) - len(new)} loaded from cache")
    _index = [{**c, "vector": cache[c["key"]]} for c in chunks]
    return _index


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.hypot(*a) * math.hypot(*b))


def search_policy_docs(query: str, top_k: int = 3) -> dict:
    index = build_index()
    vector = [float(x) for x in next(iter(_get_model().query_embed(query)))]
    ranked = sorted(index, key=lambda c: cosine(vector, c["vector"]), reverse=True)
    return {"note": "Closest matches only. They may not cover the question.", "results": [
        {"chunk_id": c["id"], "text": c["text"],
         "score": round(cosine(vector, c["vector"]), 3)}
        for c in ranked[:max(1, min(int(top_k), 5))]
    ]}
