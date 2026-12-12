"""Samer Ahmed's per-text stylometric features (spaCy en_core_web_sm), the classifier features of RQ2 and RQ3.

Ported verbatim from his `sot_research.features` (branch feature/sam-experiments). These are not the team-standard
style features of RQ1 (`style.py`): the word pattern, punctuation list and sentence-length definition differ on purpose.
"""
import re
from collections import Counter

import numpy as np
import pandas as pd

WORD = re.compile(r"\b\w+\b")
PUNCT = [".", ",", ";", ":", "!", "?", '"', "'", "(", ")", "-", "—", "–", "“", "”", "‘", "’"]
UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT",
        "SCONJ", "SYM", "VERB", "X"]
STYLE_SCALARS = ["sent_len_mean", "sent_len_sd", "word_len_mean", "mattr", "ttr", "cap_rate", "dep_dist_mean",
                 "dep_depth_mean"]


def _mattr(tokens: list, window: int = 50) -> float:
    if len(tokens) < 2:
        return np.nan
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    return float(np.mean([len(set(tokens[i:i + window])) / window for i in range(len(tokens) - window + 1)]))


def _depths(doc) -> np.ndarray:
    heads = np.array([t.head.i for t in doc], dtype=np.int64)
    depth = np.full(len(heads), -1, dtype=np.int64)
    for i in range(len(heads)):
        path, j = [], i
        while depth[j] < 0 and heads[j] != j:
            path.append(j)
            j = heads[j]
        if depth[j] < 0:
            depth[j] = 0
        base = depth[j]
        for k in reversed(path):
            base += 1
            depth[k] = base
    return depth


def _doc_features(doc, ref: dict, deps: list) -> dict:
    toks = [t for t in doc if not t.is_space]
    n = max(len(toks), 1)
    text = doc.text
    words = [w.lower() for w in WORD.findall(text)]
    nw = max(len(words), 1)
    alpha = [t.text.lower() for t in toks if t.is_alpha]
    sents = [s for s in doc.sents if any(not t.is_space for t in s)]
    sent_lens = [sum(1 for t in s if not t.is_space and not t.is_punct) for s in sents] or [0]
    depth = _depths(doc)
    f = {"n_words": len(words), "n_sentences": len(sents),
         "sent_len_mean": float(np.mean(sent_lens)), "sent_len_sd": float(np.std(sent_lens)),
         "word_len_mean": float(np.mean([len(w) for w in alpha])) if alpha else 0.0,
         "mattr": _mattr(alpha), "ttr": len(set(alpha)) / max(len(alpha), 1),
         "cap_rate": sum(t.text[:1].isupper() for t in toks if t.is_alpha) / max(len(alpha), 1),
         "dep_dist_mean": float(np.mean([abs(t.i - t.head.i) for t in toks])) if toks else 0.0,
         "dep_depth_mean": float(np.mean(depth[[t.i for t in toks]])) if toks else 0.0}
    for i, p in enumerate(PUNCT):
        f[f"punct_{i:02d}"] = text.count(p) / n
    wc = Counter(words)
    for w in ref["function_words"]:
        f[f"fw_{w}"] = wc.get(w, 0) / nw
    pos = Counter(t.pos_ for t in toks)
    for p in UPOS:
        f[f"pos_{p}"] = pos.get(p, 0) / n
    dep = Counter(t.dep_ for t in toks)
    for d in deps:
        f[f"dep_{d}"] = dep.get(d, 0) / n
    return f


def stylometric_features(texts: list[str], ref: dict, n_process: int = 1) -> pd.DataFrame:
    """Samer's per-text features for each text (row order kept). n_process > 1 only from a script with a
    __main__ guard (spaCy multiprocessing deadlocks inside Jupyter on macOS)."""
    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    nlp.max_length = 2_000_000
    deps = sorted(nlp.get_pipe("parser").labels)
    return pd.DataFrame([_doc_features(d, ref, deps) for d in nlp.pipe(texts, batch_size=32, n_process=n_process)])


def style_columns(df: pd.DataFrame) -> list:
    """Stylometric columns by allowlist: surface scalars and punctuation, function-word, UPOS and dependency rates."""
    pref = ("punct_", "fw_", "pos_", "dep_")
    return [c for c in df.columns if c in STYLE_SCALARS or
            (c.startswith(pref) and c not in ("dep_dist_mean", "dep_depth_mean", "dep_depth_max"))]
