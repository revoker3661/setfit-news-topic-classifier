"""Inference wrapper used by Phase 9 and the demo: raw text in -> cleaned -> SetFit -> label + scores.

Applying the SAME clean_text as in training is what makes predictions on new text consistent
with the evaluated model.
"""
from __future__ import annotations

import numpy as np

from src.preprocessing import clean_text
from src.utils import get_device


class NewsClassifier:
    def __init__(self, model_dir, device: str | None = None, strip_source_tags: bool = False):
        from setfit import SetFitModel
        self.model = SetFitModel.from_pretrained(str(model_dir), device=device or get_device())
        self.labels = list(self.model.labels)
        self.strip_source_tags = strip_source_tags

    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        cleaned = [clean_text(t, strip_source_tags=self.strip_source_tags) for t in texts]
        return np.asarray(self.model.predict_proba(cleaned, batch_size=batch_size, as_numpy=True))

    def predict(self, texts: list[str], batch_size: int = 64) -> list[dict]:
        probs = self.predict_proba(texts, batch_size)
        return [{"label": self.labels[int(p.argmax())], "confidence": float(p.max()),
                 "scores": {lab: float(v) for lab, v in zip(self.labels, p)}} for p in probs]
