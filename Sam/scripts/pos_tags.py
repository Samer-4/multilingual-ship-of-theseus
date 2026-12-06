"""RQ1 follow-up: which part-of-speech tags are preserved and which shift under paraphrasing.

For every original (T0) and its paraphrases (T1-T3), take the per-token rate of each of the 17 UPOS tags from the
spaCy style features (sot_style_features_v2.parquet, keyed by text hash) and compare the paraphrase with its own T0.
Reported per paraphraser and round, all 7 datasets pooled:
  t0_rate, tn_rate   mean per-token rate (share of tokens with that tag)
  rel_change         tn_rate / t0_rate - 1 (ratio of means), with a 95% article-bootstrap CI
  doc_corr           Pearson correlation between a document's T0 rate and its Tn rate (1 = the tag's level per document is kept)
  cohort             "all" = every paraphrase; "no_loops" = paraphrases with a repetition loop (a token of 3+ characters
                     repeated 5+ times in a row) left out. Pegasus produces such loops in 4-6% of its texts (often a
                     repeated phone number), which inflates its NUM and SYM rates.

Run from Sam/:  PYTHONPATH=src python scripts/pos_tags.py   (~1 min)
-> results/sot_analysis/pos_tag_shift.csv
"""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pilot.metrics import text_hash

ROOT = Path(__file__).resolve().parents[1]
DER, OUT = ROOT / "data/derived", ROOT / "results/sot_analysis/pos_tag_shift.csv"
PARA = ["chatgpt", "palm", "dipper", "pegasus(full)"]
N_BOOT, SEED = 1000, 6120

if __name__ == "__main__":
    texts = pd.read_parquet(DER / "rq2_full_texts.parquet",
                            columns=["item_id", "article_id", "rewriter", "stage", "text"])
    texts["text_hash"] = texts.text.map(text_hash)
    warnings.filterwarnings("ignore", "This pattern is interpreted as a regular expression")
    texts["loop"] = texts.text.str.contains(re.compile(r"(\b\S{3,}\b)(?:\s+\1){4,}"))
    tags = [f"pos_{t}" for t in ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON",
                                 "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]]
    feats = pd.read_parquet(DER / "sot_style_features_v2.parquet", columns=["text_hash", *tags])
    print("share of texts with a repetition loop:\n", texts.groupby(["rewriter", "stage"]).loop.mean().round(4).to_string())
    df = texts.drop(columns="text").merge(feats.drop_duplicates("text_hash"), on="text_hash", validate="m:1")
    t0 = df[df.stage == "T0"].set_index("item_id")[tags]
    rng = np.random.default_rng(SEED)
    rows = []
    for cohort, p, s in [(c, p, s) for c in ("all", "no_loops") for p in PARA for s in ("T1", "T2", "T3")]:
        tn = df[(df.rewriter == p) & (df.stage == s)].set_index("item_id")
        if cohort == "no_loops":
            tn = tn[~tn.loop]
        base = t0.loc[tn.index]
        arts = tn.article_id.to_numpy()
        ua, inv = np.unique(arts, return_inverse=True)
        # per-article sums so a bootstrap over articles is a weighted resample of these
        a0 = np.zeros((len(ua), len(tags)))
        an = np.zeros((len(ua), len(tags)))
        np.add.at(a0, inv, base.to_numpy())
        np.add.at(an, inv, tn[tags].to_numpy())
        w = rng.multinomial(len(ua), np.full(len(ua), 1 / len(ua)), size=N_BOOT)   # (B, articles)
        boot = (w @ an) / (w @ a0) - 1
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for k, tag in enumerate(tags):
            x, y = base[tag].to_numpy(), tn[tag].to_numpy()
            rows.append({"cohort": cohort, "variant": p, "round": s, "tag": tag[4:], "t0_rate": x.mean(), "tn_rate": y.mean(),
                         "rel_change": y.mean() / x.mean() - 1 if x.mean() > 0 else np.nan,
                         "ci_low": lo[k], "ci_high": hi[k],
                         "doc_corr": np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan,
                         "n_docs": len(tn)})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(OUT, index=False)
    o3 = out[(out["round"] == "T3") & (out.cohort == "no_loops")]
    t3 = o3.pivot(index="tag", columns="variant", values="rel_change")[PARA]
    t3.insert(0, "t0_rate", o3[o3.variant == "chatgpt"].set_index("tag").t0_rate)
    print("Relative change in per-token rate at T3, repetition loops excluded (0 = preserved):")
    print((t3.sort_values("t0_rate", ascending=False)).round(3).to_string())
    print(f"wrote {OUT}")
