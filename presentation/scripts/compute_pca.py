"""PCA of paraphraser stylometric features for the RQ3 slides (slide 9 feature matrix, slide 11 fingerprints).

Reads (never writes) the research inputs:
  * the Ship of Theseus corpus (../Ship_of_theseus_paraphrased_copus next to the repo, or --sot)
  * data/translation_pilot/texts.parquet           Samer's translator texts: defines his matched XSum cohort
  * data/translation_pilot/cache/text_features_*.parquet  only for Samer's 100-word function-word list (fw_* columns)
  * src/ship_of_theseus/stylometry.py            Samer's 187 stylometric features, ported verbatim

Cohort: the RQ3 matched XSum cohort rebuilt the way experiments/rq3_fingerprints/rq3_fingerprint.py builds it: XSum documents that
all 3 translators completed (T1-T3) AND all 4 paraphrasers completed (T1-T3). Expected: 178 documents, 31 articles.

Projection: median imputation + standardisation + PCA, all fitted ONCE on the pooled T1-T3 paraphrase texts
(the same rows the RQ3 stylometric classifier sees). T0 originals and every round are projected into that one
fixed space, so positions are comparable across rounds. Two views are written:
  raw          PCA of the standardised features
  doc_centred  each document's mean over its 12 paraphrases (4 paraphrasers x 3 rounds) subtracted first, which
               removes topic/content variance without using paraphraser labels PCA is a 2-D view for the slides; the RQ3 classifier is a
logistic regression on all 187 standardised features, not on these two components.

Writes presentation/data/pca_rq3.json. Runtime ~2-4 min on a laptop (spaCy en_core_web_sm, ~2,300 texts).

Usage (from the repo root):
  PYTHONPATH=src python presentation/scripts/compute_pca.py [--sot DIR]
"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ship_of_theseus.corpus import load_corpus
from ship_of_theseus.stylometry import STYLE_SCALARS, style_columns, stylometric_features

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "presentation" / "data" / "pca_rq3.json"
PARAPHRASERS = ["chatgpt", "palm", "dipper", "pegasus(full)"]
TRANSLATORS = ["madlad-3b", "nllb", "qwen3-4b"]
STAGES = ["T1", "T2", "T3"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def family(col: str) -> str:
    if col in STYLE_SCALARS:  # includes dep_dist_mean / dep_depth_mean, which are surface scalars, not labels
        return "surface"
    if col.startswith("punct_"):
        return "punctuation"
    if col.startswith("fw_"):
        return "function words"
    if col.startswith("pos_"):
        return "POS tags"
    if col.startswith("dep_"):
        return "dependencies"
    return "surface"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sot", type=Path, default=REPO.parent / "Ship_of_theseus_paraphrased_copus")
    a = ap.parse_args()
    t0 = time.time()

    texts_path = REPO / "data/translation_pilot/texts.parquet"
    tr = pd.read_parquet(texts_path)
    tr = tr[tr.translator.isin(TRANSLATORS) & tr.stage.isin(STAGES) & (tr.status == "valid")]
    his = set.intersection(*(set(tr[(tr.translator == t) & (tr.stage == s)].item_id)
                             for t in TRANSLATORS for s in STAGES))

    c = load_corpus(a.sot, datasets=["xsum"])
    c = c[c.variant.isin(PARAPHRASERS + ["original"])].copy()
    c["item_id"] = "xsum|" + c.source + "|" + c.key
    c = c.drop_duplicates(["item_id", "variant", "round"])
    c = c[c.text.str.strip().str.len() > 0]
    para = c[c.variant.isin(PARAPHRASERS)]
    complete = set.intersection(*(set(para[(para.variant == p) & (para["round"] == k)].item_id)
                                  for p in PARAPHRASERS for k in (1, 2, 3)))
    cohort = sorted(complete & his)
    pool = c[c.item_id.isin(cohort)].copy()
    pool["stage"] = "T" + pool["round"].astype(str)
    pool = pool[(pool.variant == "original") & (pool.stage == "T0") | pool.variant.isin(PARAPHRASERS)]
    pool = pool.sort_values(["item_id", "variant", "round"]).reset_index(drop=True)
    n_articles = pool.key.nunique()
    print(f"cohort: {len(cohort)} documents, {n_articles} articles, {len(pool):,} texts (incl. T0)", flush=True)

    feat_cache = next((REPO / "data/translation_pilot/cache").glob("text_features__*.parquet"))
    fw = [col[3:] for col in pd.read_parquet(feat_cache).columns if col.startswith("fw_")]
    assert len(fw) == 100, len(fw)
    feats = stylometric_features(pool.text.tolist(), {"function_words": fw}, n_process=1)
    print(f"features: {feats.shape}, {time.time() - t0:.0f}s", flush=True)
    cols = style_columns(feats)

    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    is_fit = pool.variant.isin(PARAPHRASERS).to_numpy()
    imp = SimpleImputer(strategy="median").fit(feats.loc[is_fit, cols])
    sc = StandardScaler().fit(imp.transform(feats.loc[is_fit, cols]))
    Z = sc.transform(imp.transform(feats[cols]))
    doc_index = {d: i for i, d in enumerate(cohort)}
    docs = pool.item_id.map(doc_index).to_numpy()
    # View 2 ("document-centred"): subtract each document's mean over its 12 paraphrases (4 paraphrasers x 3
    # rounds). This removes what the document is about without using the paraphraser labels.
    doc_mean = np.zeros((len(cohort), Z.shape[1]))
    for d in range(len(cohort)):
        doc_mean[d] = Z[(docs == d) & is_fit].mean(axis=0)
    views = {}
    for name, M in (("raw", Z), ("doc_centred", Z - doc_mean[docs])):
        pca = PCA(n_components=10, random_state=6120).fit(M[is_fit])
        P = pca.transform(M)
        # PCA signs are arbitrary: anchor them so re-running gives the same picture.
        for k, anchor in ((0, "sent_len_mean"), (1, "punct_01")):
            if pca.components_[k, cols.index(anchor)] < 0:
                pca.components_[k] *= -1
                P[:, k] *= -1

        def top_loadings(k: int, n: int = 6):
            w = pca.components_[k]
            idx = np.argsort(-np.abs(w))[:n]
            return [{"feature": cols[i], "family": family(cols[i]), "loading": round(float(w[i]), 3)} for i in idx]

        views[name] = {"explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
                       "loadings": {"PC1": top_loadings(0), "PC2": top_loadings(1)},
                       "xy": [[round(float(P[i, 0]), 3), round(float(P[i, 1]), 3)] for i in range(len(pool))]}

    points = [{"doc": int(docs[i]), "article": r.key, "source": r.source,
               "rewriter": "original" if r.variant == "original" else r.variant, "stage": r.stage}
              for i, r in pool.iterrows()]

    # Slide 9: a small, real slice of the standardised feature matrix (4 documents x 4 paraphrasers at T3).
    rng = np.random.default_rng(6120)
    sample_docs = sorted(rng.choice(len(cohort), size=4, replace=False).tolist())
    rows = []
    for d in sample_docs:
        for p in PARAPHRASERS:
            j = pool.index[(pool.item_id == cohort[d]) & (pool.variant == p) & (pool.stage == "T3")][0]
            rows.append({"doc": d, "rewriter": p, "z": [round(float(np.clip(v, -3, 3)), 2) for v in Z[j]]})

    out = {
        "_generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "_generator": "presentation/scripts/compute_pca.py",
        "_note": ("Computed for the presentation from the research inputs; not a committed research result. "
                  "PCA is a visualisation of the stylometric feature space, not the RQ3 classifier."),
        "inputs": {"corpus": str(a.sot.name) + "/paraphrased_datasets/xsum_paraphrased.csv",
                   "cohort_from": f"data/translation_pilot/texts.parquet ({sha(texts_path)})",
                   "function_words_from": f"{feat_cache.relative_to(REPO)} (fw_* columns)",
                   "features": "pilot.attribution.stylometric_features (Samer's 187-feature set)"},
        "cohort": {"documents": len(cohort), "articles": int(n_articles),
                   "texts_fitted": int(is_fit.sum()), "paraphrasers": PARAPHRASERS, "stages": STAGES},
        "fit": "median impute + standardise + PCA, fitted once on pooled T1-T3 paraphrase texts; T0 projected",
        "n_features": len(cols),
        "views": views,
        "points": points,
        "matrix_sample": {"columns": cols, "families": [family(c_) for c_ in cols], "rows": rows,
                          "note": "z-scores (clipped to +-3) of 4 cohort documents x 4 paraphrasers at T3"},
    }
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(REPO)} ({OUT.stat().st_size / 1e3:.0f} kB), "
          f"EVR raw {views['raw']['explained_variance_ratio'][:2]}, "
          f"doc-centred {views['doc_centred']['explained_variance_ratio'][:2]}, {time.time() - t0:.0f}s")
