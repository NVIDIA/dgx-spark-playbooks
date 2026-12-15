"""
embed_rank.py — semantic scorer for keymoments.moment_from_query().

Uses sentence-transformers for real meaning-matching if it's installed; otherwise falls
back to keyword overlap so the pipeline ALWAYS runs (graceful degradation — a core
principle here). Returns a scorer(query, text)->float you pass to moment_from_query(scorer=...).
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

MODEL_NAME = "all-MiniLM-L6-v2"   # 384-dim; the one model used for all semantic scoring + the vector index
_MODEL = None
_EMB_CACHE = {}   # (model, hash(texts)) -> normalized embeddings tensor (encode the corpus ONCE)
import threading as _threading
_MODEL_LOCK = _threading.Lock()   # mcp_server warms _model() on a background thread at startup (2026-09-15:
#                                   the cold load was ~17s INSIDE the user's first "find" turn); the lock stops
#                                   a real search racing that warm-up into a double load.


def _model(model_name: str = "all-MiniLM-L6-v2"):
    global _MODEL
    try:
        from sentence_transformers import SentenceTransformer  # noqa
    except ImportError:
        return None
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                from sentence_transformers import SentenceTransformer
                _MODEL = SentenceTransformer(model_name)
    return _MODEL


def rank(query: str, texts, model_name: str = "all-MiniLM-L6-v2"):
    """Score each text against the query. Encodes the corpus ONCE (cached in-process) and only the
    query per call — so repeated searches are ~instant instead of re-embedding every segment (the
    old per-call scorer was O(n) encodes/search = tens of seconds). Keyword fallback if ST absent."""
    texts = list(texts)
    m = _model(model_name)
    if m is None:
        from keymoments import _keyword_scorer as kw
        return [kw(query, t) for t in texts]
    from sentence_transformers import util
    key = (model_name, hash(tuple(texts)))
    emb = _EMB_CACHE.get(key)
    if emb is None:
        emb = m.encode(texts, convert_to_tensor=True, normalize_embeddings=True,
                       batch_size=64, show_progress_bar=False)
        if len(_EMB_CACHE) >= 256:           # bound the in-process corpus cache on a long-lived server
            _EMB_CACHE.pop(next(iter(_EMB_CACHE)))
        _EMB_CACHE[key] = emb
    qe = m.encode([query], convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    return util.cos_sim(qe, emb)[0].tolist()


def encode(texts, model_name: str = MODEL_NAME):
    """L2-normalized float32 embeddings [N x dim] for `texts` — for PERSISTING to the vector index at
    prep. Returns None if sentence-transformers isn't installed (callers fall back to keyword/rank())."""
    m = _model(model_name)
    if m is None:
        return None
    import numpy as np
    arr = m.encode(list(texts), normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    return np.asarray(arr, dtype="float32")


def rank_with(query: str, emb, model_name: str = MODEL_NAME):
    """Cosine scores of `query` vs a PRECOMPUTED normalized embedding matrix (emb @ q). This is the fast
    path: encode ONLY the query, then a matmul — no corpus re-encode. None if no model / no emb."""
    m = _model(model_name)
    if m is None or emb is None:
        return None
    import numpy as np
    q = np.asarray(m.encode([query], normalize_embeddings=True, show_progress_bar=False), dtype="float32")[0]
    return (np.asarray(emb, dtype="float32") @ q).tolist()


def get_scorer(model_name: str = "all-MiniLM-L6-v2"):
    """Return a scorer(query, text)->float. Embedding-based if available, else keyword."""
    try:
        from sentence_transformers import SentenceTransformer, util
    except ImportError:
        from keymoments import _keyword_scorer
        print("[embed_rank] sentence-transformers not installed -> keyword fallback")
        return _keyword_scorer

    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer(model_name)

    def scorer(query: str, text: str) -> float:
        qe = _MODEL.encode(query, convert_to_tensor=True, normalize_embeddings=True)
        te = _MODEL.encode(text, convert_to_tensor=True, normalize_embeddings=True)
        return float(util.cos_sim(qe, te))

    return scorer


def best_segment(query: str, segments: list[dict], model_name: str = "all-MiniLM-L6-v2"):
    """Convenience: return the highest-scoring transcript segment for a query."""
    scorer = get_scorer(model_name)
    return max(segments, key=lambda s: scorer(query, s["text"])) if segments else None
