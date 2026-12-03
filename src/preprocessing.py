"""Text cleaning shared by training, evaluation and inference (including the demo).

Why one shared function: the model must see text formatted exactly the same way at
inference time as during training, so every entry point imports `clean_text` from here.

Why it is safe to apply to the test set: the cleaning is stateless (fixed rules, nothing
is learned from the data), so it cannot leak test information into training.
"""
from __future__ import annotations

import html
import re

# AG News stores HTML entities with the '&' replaced by a space, e.g. "he #39;s", "R amp;D",
# and sometimes intact ("&lt;b&gt;"). The leading '&' OR that one space is consumed, so
# "he #39;s" -> "he's" (not "he 's") and "R amp;D" -> "R&D".
_NAMED_ENTITY = re.compile(r"[& ]?\b(quot|amp|lt|gt|nbsp|apos);")
_NUMERIC_ENTITY = re.compile(r"[& ]?#(\d{2,5});")
_HTML_TAG = re.compile(r"<[^<>]{0,500}>")
_ESCAPED_DOLLAR = re.compile(r"\\+\$")
_BACKSLASH = re.compile(r"\\+")
_SOURCE_TAG = re.compile(r"\((?:Reuters|AP|AFP|CP)\)\s*[-\u2013\u2014]*\s*")
_WHITESPACE = re.compile(r"\s+")
_UNICODE_PUNCT = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": " - ", "\u2026": "...", "\u2022": "-", "\xa0": " ",
    "\ufffd": " ",  # replacement char from broken encodings
})

# Patterns counted before/after cleaning in the Phase 1 report.
ARTIFACT_PATTERNS = {
    "html_entity": r"&?\b(?:quot|amp|lt|gt|nbsp|apos);|&?#\d{2,5};",
    "html_tag": r"<[^<>]+>",
    "backslash": r"\\",
    "multi_space": r"\s{2,}",
}


def clean_text(text: str, strip_source_tags: bool = False) -> str:
    """Repair encoding artifacts while keeping the natural text.

    Deliberately NOT done: lowercasing, stopword removal, stemming, punctuation removal.
    Transformer embedding models are pre-trained on natural text, and those steps destroy
    information they use (casing of names like "Apple", negations, sentence structure).
    """
    t = str(text)
    t = _ESCAPED_DOLLAR.sub("$", t)            # "\$200m" -> "$200m"
    t = _BACKSLASH.sub(" ", t)                 # stray line-break backslashes
    for _ in range(2):                         # twice, for double-encoded entities
        t = _NAMED_ENTITY.sub(r"&\1;", t)
        t = _NUMERIC_ENTITY.sub(r"&#\1;", t)
        t = html.unescape(t)
    t = _HTML_TAG.sub(" ", t)                  # "<b>...</b>", "<A HREF=...>SAFM.O</A>" -> keep inner text
    t = t.translate(_UNICODE_PUNCT)            # curly quotes / dashes -> ASCII
    if strip_source_tags:                      # optional ablation: "(Reuters) -" etc.
        t = _SOURCE_TAG.sub(" ", t)
    return _WHITESPACE.sub(" ", t).strip()


def dedup_key(text: str) -> str:
    """Aggressive normalisation used ONLY to detect duplicates, never as model input."""
    return re.sub(r"[^a-z0-9]", "", text.lower())
