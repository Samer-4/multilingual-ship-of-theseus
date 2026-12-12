"""Team-standard style features and the combined style score used on the retained scale (RQ1).

These are not the classifier features of RQ2/RQ3 (`stylometry.py`): the word pattern, punctuation list and
sentence-length definition differ on purpose.
"""

import re
import warnings

import numpy as np
import pandas as pd

from .corpus import text_hash
from .lexical import WORD

PUNCT = [",", ".", ";", ":", "!", "?", '"', "'", "(", "-"]


def mattr(tokens: list[str], window: int = 50) -> float:
    """Moving-average type-token ratio (length-robust lexical diversity)."""
    if len(tokens) < 2:
        return np.nan
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    return float(np.mean([len(set(tokens[i:i + window])) / window for i in range(len(tokens) - window + 1)]))


def _depths(doc) -> np.ndarray:
    """Dependency depth of every token in O(n): one pass over head indices, memoized.
    (Walking token.head per token creates a spaCy Token object at every step, which was the bottleneck.)"""
    heads = np.array([t.head.i for t in doc], dtype=np.int64)
    depth = np.full(len(heads), -1, dtype=np.int64)
    for i in range(len(heads)):
        path, j = [], i
        while depth[j] < 0 and heads[j] != j:
            path.append(j)
            j = heads[j]
        base = 0 if heads[j] == j and depth[j] < 0 else depth[j]
        if depth[j] < 0:
            depth[j] = 0
        for k in reversed(path):
            base += 1
            depth[k] = base
    return depth


def style_features(doc, function_words: list[str], pos_tags: list[str], dep_labels: list[str] = (),
                   mfw: list[str] = ()) -> dict:
    """Dense stylometric features of one spaCy doc (all rates per token, so length-normalized).
    deplab_* (dependency-label rates) and mfw_* (most-frequent-word rates, for Burrows' Delta) feed the
    distance metrics ported from Samer's pipeline."""
    toks = [t for t in doc if not t.is_space]
    n = max(len(toks), 1)
    words = [t.text.lower() for t in toks if t.is_alpha]
    sents = [s for s in doc.sents if any(not t.is_space for t in s)]
    sent_lens = [sum(1 for t in s if not t.is_space) for s in sents] or [0]
    feats = {
        "sent_len_mean": float(np.mean(sent_lens)), "sent_len_sd": float(np.std(sent_lens)),
        "word_len_mean": float(np.mean([len(w) for w in words])) if words else 0.0,
        "mattr": mattr(words), "cap_rate": sum(t.text[:1].isupper() for t in toks if t.is_alpha) / max(len(words), 1),
        "dep_depth_mean": float(np.mean(_depths(doc)[[t.i for t in toks]])) if toks else 0.0,
    }
    text = doc.text
    for p in PUNCT:
        feats[f"punct_{p}"] = text.count(p) / n
    counts = pd.Series(words).value_counts() if words else pd.Series(dtype=float)
    for w in function_words:
        feats[f"fw_{w}"] = counts.get(w, 0) / n
    pos = pd.Series([t.pos_ for t in toks]).value_counts() if toks else pd.Series(dtype=float)
    for p in pos_tags:
        feats[f"pos_{p}"] = pos.get(p, 0) / n
    dep = pd.Series([t.dep_ for t in toks]).value_counts() if toks else pd.Series(dtype=float)
    for d in dep_labels:
        feats[f"deplab_{d}"] = dep.get(d, 0) / n
    for w in mfw:
        feats[f"mfw_{w}"] = counts.get(w, 0) / n
    return feats


UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN",
        "PUNCT", "SCONJ", "SYM", "VERB", "X"]


def reference_subset(reference: pd.DataFrame, n_per_dataset: int, seed: int) -> pd.DataFrame:
    """The reference texts that fix the function-word list, the z-scoring and the char n-gram vocabulary."""
    return (reference.groupby("dataset", group_keys=False)
            .apply(lambda d: d.sample(n_per_dataset, random_state=seed)).reset_index(drop=True))


def top_words(texts, n: int = 150) -> list[str]:
    """The n most frequent lowercase alphabetic words (Burrows' Delta vocabulary), fitted on reference texts."""
    words = pd.Series([w.lower() for t in texts for w in WORD.findall(t)])
    return list(words.value_counts().index[:n])


def top_function_words(texts, n: int = 100) -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    words = pd.Series([w.lower() for t in texts for w in t.split()])
    return list(words[words.isin(ENGLISH_STOP_WORDS)].value_counts().index[:n])


def extract_style(texts: list[str], function_words: list[str], mfw: list[str], n_process: int = 1) -> pd.DataFrame:
    """spaCy parse + style_features for each text; returns one row per text with its `text_hash`.
    Use n_process > 1 only from a script with a __main__ guard (it deadlocks inside Jupyter on macOS)."""
    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    nlp.max_length = 2_000_000
    dep_labels = sorted(nlp.get_pipe("parser").labels)
    rows = [style_features(doc, function_words, UPOS, dep_labels, mfw)
            for doc in nlp.pipe(texts, batch_size=64, n_process=n_process)]
    return pd.DataFrame(rows).assign(text_hash=[text_hash(t) for t in texts])


# Components grouped by what they measure. The combined `style` is the mean of the family scores, each
# the mean of its components on the retained scale, so overlapping measures (e.g. two function-word
# metrics) don't get double weight and 100 function-word dimensions can't drown out 6 surface features.
STYLE_FAMILIES = {
    "surface": ["style_surface"],
    "punctuation": ["style_punctuation", "punct_l1"],
    "function_words": ["style_function_words", "fw_cosine", "burrows_delta"],
    "syntax": ["style_syntax_pos", "pos_jsd", "dep_jsd"],
    "character": ["style_charngram", "char3_cosine"],
}
STYLE_COMPONENTS = [c for cs in STYLE_FAMILIES.values() for c in cs]


SURFACE = ["sent_len_mean", "sent_len_sd", "word_len_mean", "mattr", "cap_rate", "dep_depth_mean"]


def _rowcos(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((nx > 0) & (ny > 0), (x * y).sum(1) / (nx * ny), np.nan)


def _rowjsd(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence (log2, 0-1) per row; NaN where either distribution is empty."""
    sp, sq = p.sum(1, keepdims=True), q.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p, q = p / sp, q / sq
        m = (p + q) / 2
        kl = lambda a: np.where(a > 0, a * np.log2(a / m), 0).sum(1)
        out = (kl(p) + kl(q)) / 2
    return np.where((sp[:, 0] > 0) & (sq[:, 0] > 0), out, np.nan)


class StyleScorer:
    """Per-pair style components. Everything that needs fitting (z-scores, Burrows' Delta means/SDs, the char
    n-gram TF-IDF vocabulary) is fitted on held-out reference texts, so no rewritten output shapes the measure.

    Block cosines (z-scored features): style_surface, style_punctuation, style_function_words, style_syntax_pos.
    Char n-grams: style_charngram (char_wb 2-4 TF-IDF cosine), char3_cosine (raw char 3-gram cosine, hashed).
    Distances: punct_l1 (L1 of punctuation rates), pos_jsd / dep_jsd (Jensen-Shannon divergence of UPOS /
    dependency-label distributions), burrows_delta (mean |z| difference over the reference's most frequent words).
    """

    def __init__(self, feats: pd.DataFrame, ref_texts: list[str]):
        from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer

        self.feats = feats.drop_duplicates("text_hash").set_index("text_hash")
        cols = list(self.feats.columns)
        ref = self.feats.loc[[text_hash(t) for t in ref_texts]]
        self.mu, self.sd = ref.mean(), ref.std().replace(0, np.nan)
        self.blocks = {
            "style_surface": SURFACE,
            "style_punctuation": [c for c in cols if c.startswith("punct_")],
            "style_function_words": [c for c in cols if c.startswith("fw_")],
            "style_syntax_pos": [c for c in cols if c.startswith("pos_")],
        }
        self.dep = [c for c in cols if c.startswith("deplab_")]
        self.mfw = [c for c in cols if c.startswith("mfw_")]
        assert self.dep and self.mfw, "style features predate the v2 standard; re-run experiments/rq1_decay/style_features.py"
        self.charwb = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True).fit(ref_texts)
        self.char3 = HashingVectorizer(analyzer="char", ngram_range=(3, 3), n_features=2**22, alternate_sign=False,
                                       norm="l2", preprocessor=lambda t: re.sub(r"\s+", " ", t.lower()))

    def score(self, ref: pd.Series, hyp: pd.Series, chunk: int = 20_000) -> pd.DataFrame:
        parts = []
        for s in range(0, len(ref), chunk):
            r, h = ref.iloc[s:s + chunk], hyp.iloc[s:s + chunk]
            fr = self.feats.loc[[text_hash(t) for t in r]]
            fh = self.feats.loc[[text_hash(t) for t in h]]
            z = lambda f, c: ((f[c] - self.mu[c]) / self.sd[c]).fillna(0).to_numpy()
            out = {k: _rowcos(z(fr, c), z(fh, c)) for k, c in self.blocks.items()}
            pu = self.blocks["style_punctuation"]
            out["punct_l1"] = np.abs(fr[pu].to_numpy() - fh[pu].to_numpy()).sum(1)
            out["fw_cosine"] = _rowcos(fr[self.blocks["style_function_words"]].to_numpy(),
                                       fh[self.blocks["style_function_words"]].to_numpy())
            out["pos_jsd"] = _rowjsd(fr[self.blocks["style_syntax_pos"]].to_numpy(),
                                     fh[self.blocks["style_syntax_pos"]].to_numpy())
            out["dep_jsd"] = _rowjsd(fr[self.dep].to_numpy(), fh[self.dep].to_numpy())
            zr = ((fr[self.mfw] - self.mu[self.mfw]) / self.sd[self.mfw]).to_numpy()
            zh = ((fh[self.mfw] - self.mu[self.mfw]) / self.sd[self.mfw]).to_numpy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out["burrows_delta"] = np.nanmean(np.abs(zr - zh), axis=1)
            dot = lambda v: np.asarray(v.transform(r).multiply(v.transform(h)).sum(axis=1)).ravel()
            out["style_charngram"], out["char3_cosine"] = dot(self.charwb), dot(self.char3)
            parts.append(pd.DataFrame(out))
        return pd.concat(parts, ignore_index=True)[STYLE_COMPONENTS]


def add_style_composite(df: pd.DataFrame) -> pd.DataFrame:
    """Family scores (style_fam_*) and the combined `style_ret` from the components' *_ret columns."""
    for fam, comps in STYLE_FAMILIES.items():
        df[f"style_fam_{fam}_ret"] = df[[f"{c}_ret" for c in comps]].mean(axis=1)
    df["style_ret"] = df[[f"style_fam_{f}_ret" for f in STYLE_FAMILIES]].mean(axis=1)
    return df
