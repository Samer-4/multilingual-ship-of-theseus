"""Collect everything the Manim scenes need into one small JSON file (presentation/manim/data/anim_data.json).

Run from the repository root:  python presentation/manim/prepare_data.py
Reads the committed result tables (results/) plus data/derived/rq2_full_texts.parquet (the RQ2 full-corpus texts)
for the example chain and the RQ3 projection. Every number shown in the animations comes from here, so the videos
match the result tables. The projection step takes ~8 min on a laptop.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # repository root
RES, DER = ROOT / "results", ROOT / "data" / "derived"
OUT = Path(__file__).resolve().parent / "data" / "anim_data.json"
PARA = ["chatgpt", "palm", "dipper", "pegasus(full)"]
EXAMPLE = "xsum|Human|xsum-4788"


def example_chain(texts: pd.DataFrame) -> dict:
    d = texts[texts.item_id == EXAMPLE]
    out = {"T0": d[d.stage == "T0"].text.iloc[0].strip()}
    for p in PARA:
        out[p] = [d[(d.rewriter == p) & (d.stage == s)].text.iloc[0].strip() for s in ("T1", "T2", "T3")]
    return out


def rq1() -> dict:
    dc = pd.read_csv(RES / "rq1_decay/decay_curves.csv")
    curves = {}
    for m in ("word_retention", "mpnet_cosine", "bertscore_f1_rescaled", "style", "entity_recall", "number_recall"):
        x = dc[(dc.metric == m) & dc.variant.isin(PARA)]
        curves[m] = {p: [1.0] + x[x.variant == p].sort_values("round")["mean"].round(4).tolist() for p in PARA}
    # share of the T0 -> T3 loss that has already happened at T1
    t1_share = {m: {p: round((1 - c[p][1]) / (1 - c[p][3]), 3) for p in PARA} for m, c in curves.items()}
    blocks = pd.read_csv(RES / "rq1_decay/style_blocks_T3.csv").set_index("variant").loc[PARA]
    return {"curves": curves, "t1_share": t1_share,
            "style_blocks_T3": {"families": blocks.columns.tolist(), "values": blocks.round(3).values.tolist()}}


def rq2() -> dict:
    s = pd.read_csv(RES / "rq2_attribution/full_scores.csv")
    s = s[(s.dataset == "all") & (s.model == "tfidf_char") & (s.ablation == "opening_removed")]
    t0 = float(s[s.rewriter == "original"].macro_f1.iloc[0])
    f1 = {p: [round(t0, 4)] + s[s.rewriter == p].sort_values("stage").macro_f1.round(4).tolist() for p in PARA}
    retained = {p: s[s.rewriter == p].sort_values("stage").retained.round(4).tolist() for p in PARA}
    tk = pd.read_csv(RES / "rq2_attribution/full_rewriter_takeover.csv")
    tk = tk[(tk.dataset == "all") & (tk["class"] == "OpenAI")].set_index("rewriter").share
    return {"f1": f1, "chance": round(float(s.chance.iloc[0]), 4), "retained": retained,
            "takeover_openai": {k: round(float(v), 4) for k, v in tk.items()}}


def rq3_scores() -> dict:
    s = pd.read_csv(RES / "rq3_fingerprints/full_scores_main.csv")
    a = s[s.dataset == "all"]
    sc = {m: a[(a.model == m) & a.stage.isin(["T1", "T2", "T3"])].sort_values("stage").corrected.round(3).tolist()
          for m in ("tfidf_char", "tfidf_word", "stylometric", "length_only")}
    pooled = {m: round(float(a[(a.model == m) & (a.stage == "T1-T3")].corrected.iloc[0]), 3) for m in sc}
    pc = pd.read_csv(RES / "rq3_fingerprints/full_per_class.csv")
    pc = pc[pc.model == "tfidf_char"].set_index("class").f1.round(3).to_dict()
    return {"corrected": sc, "pooled": pooled, "per_class_char": pc}


def rq3_projection(texts: pd.DataFrame, n_test_articles=120, seed=6120) -> dict:
    """2-D picture of what the paraphraser classifier sees: char n-gram TF-IDF -> SVD -> LDA, fitted on training
    articles (all rounds), applied to held-out articles. Each held-out document keeps its id across rounds, so a dot can
    move from its T1 to its T2 and T3 position. Illustration only: the reported scores come from rq3_full.py."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import silhouette_score

    rng = np.random.default_rng(seed)
    p = texts[texts.rewriter.isin(PARA)].copy()
    full = p.groupby("item_id").size()
    p = p[p.item_id.isin(full[full == 12].index)]           # documents with all 4 paraphrasers x 3 rounds
    arts = np.array(sorted(p.article_id.unique()))
    test_arts = set(rng.choice(arts, n_test_articles, replace=False))
    train_arts = set(rng.choice(sorted(set(arts) - test_arts), 1500, replace=False))
    tr, te = p[p.article_id.isin(train_arts)], p[p.article_id.isin(test_arts)]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=60_000)
    svd = TruncatedSVD(300, random_state=seed)
    lda = LinearDiscriminantAnalysis(n_components=2)
    Z = lda.fit_transform(svd.fit_transform(vec.fit_transform(tr.text)), tr.rewriter)
    Zt = lda.transform(svd.transform(vec.transform(te.text)))
    lo, hi = np.percentile(Z, 1, axis=0), np.percentile(Z, 99, axis=0)
    Zt = np.clip((Zt - lo) / (hi - lo) * 2 - 1, -1.15, 1.15)      # roughly into [-1, 1]
    te = te.assign(x=Zt[:, 0].round(3), y=Zt[:, 1].round(3))
    sil = {s: round(float(silhouette_score(Zt[te.stage == s], te[te.stage == s].rewriter)), 3)
           for s in ("T1", "T2", "T3")}
    docs = te.item_id.unique()
    keep = set(rng.choice(docs, min(len(docs), 220), replace=False))
    te = te[te.item_id.isin(keep)]
    pts = [{"doc": i, "rewriter": r, **{s: [float(g[g.stage == s].x.iloc[0]), float(g[g.stage == s].y.iloc[0])]
                                         for s in ("T1", "T2", "T3")}}
           for (i, r), g in te.groupby(["item_id", "rewriter"])]
    print(f"projection: {len(pts)} chains from {len(keep)} held-out documents | silhouette by round {sil}")
    return {"points": pts, "silhouette": sil}


if __name__ == "__main__":
    texts = pd.read_parquet(DER / "rq2_full_texts.parquet")
    data = {"example": example_chain(texts), "rq1": rq1(), "rq2": rq2(),
            "rq3": {**rq3_scores(), "projection": rq3_projection(texts)}}
    OUT.write_text(json.dumps(data, indent=1))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
