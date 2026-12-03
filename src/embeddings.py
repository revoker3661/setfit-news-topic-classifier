"""Sentence-embedding helper with an on-disk cache (re-used by Phase 3 and Phase 4)."""
from __future__ import annotations

import hashlib
import re
import time

import numpy as np

from src.utils import free_memory, get_device, resolve_path

_LOADED: dict = {}          # model_name -> SentenceTransformer (kept while comparing on one model)
LAST_ENCODE_STATS: dict = {}  # tag -> {"texts": n, "seconds": s} for the most recent non-cached encode


def _cache_path(cfg: dict, model_name: str, texts: list[str], tag: str):
    h = hashlib.sha256()
    h.update(str(cfg["model"]["max_seq_length"]).encode())
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\0")
    safe = re.sub(r"[^A-Za-z0-9_.-]", "__", model_name)
    folder = resolve_path(cfg["paths"]["output_dir"]) / "cache" / "embeddings" / safe
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{tag}_{h.hexdigest()[:16]}.npy"


def load_model(cfg: dict, model_name: str):
    if model_name not in _LOADED:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name, device=get_device())
        model.max_seq_length = cfg["model"]["max_seq_length"]
        _LOADED[model_name] = model
    return _LOADED[model_name]


def model_info(cfg: dict, model_name: str) -> dict:
    model = load_model(cfg, model_name)
    return {
        "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "embedding_dim": int(model.get_sentence_embedding_dimension()),
    }


def unload_model(model_name: str) -> None:
    """Free memory before the next candidate (matters on an integrated GPU sharing system RAM)."""
    _LOADED.pop(model_name, None)
    free_memory()


def encode(cfg: dict, model_name: str, texts: list[str], tag: str, log=None, batch_size: int = 64) -> np.ndarray:
    """L2-normalised embeddings from a frozen (not fine-tuned) model. Cached by model + exact texts."""
    path = _cache_path(cfg, model_name, texts, tag)
    if path.exists():
        if log:
            log.info(f"  embeddings [{tag}] loaded from cache")
        return np.load(path)

    model = load_model(cfg, model_name)
    if log:
        log.info(f"  encoding {len(texts)} texts [{tag}] with {model_name} on {model.device}")
    t0 = time.perf_counter()
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True)
    LAST_ENCODE_STATS[tag] = {"texts": len(texts), "seconds": time.perf_counter() - t0}
    np.save(path, emb)
    return emb
