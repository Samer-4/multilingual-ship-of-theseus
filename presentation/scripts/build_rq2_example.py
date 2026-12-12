"""One real RQ2 classification example for the "four classifiers" slide -> presentation/data/rq2_example.json.

For one original (default: an eli5 answer written by a Human) and its third ChatGPT rewrite, it records
  * the text, with the shared opening that every source version starts with (removed before classification);
  * what each of the four classifiers reads from the opening-removed text: example character n-grams and word
    n-grams, a few of the 187 stylometric rates, and the 4 length features, computed with pilot.attribution;
  * each classifier's prediction in the full-corpus run (rq2_full.py, opening_removed), as the vote over 5 repeats.

The default item was chosen because the three text classifiers name its source correctly on the original, the
length-only control does not, and after three ChatGPT rewrites the classifiers say OpenAI: the slide's point.

Needs data/derived/rq2_full_texts.parquet, rq2_full_predictions.parquet, sot_style_vocab.json and spaCy.
Usage (from the repo root; seconds):
  PYTHONPATH=src <python with spaCy> presentation/scripts/build_rq2_example.py [--item ID]
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ship_of_theseus.attribution import strip_opening
from ship_of_theseus.stylometry import PUNCT, style_columns, stylometric_features

REPO = Path(__file__).resolve().parents[2]
D = REPO / "data" / "derived"
OUT = REPO / "presentation" / "data" / "rq2_example.json"
MODELS = ["tfidf_char", "tfidf_word", "stylometric", "length_only"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", default="eli5|Human|eli5-16773")
    a = ap.parse_args()
    dataset = a.item.split("|")[0]

    t = pd.read_parquet(D / "rq2_full_texts.parquet")
    sub = t[(t.item_id == a.item) & (((t.rewriter == "original") & (t.stage == "T0"))
                                      | ((t.rewriter == "chatgpt") & (t.stage == "T3")))].copy()
    assert len(sub) == 2, f"{a.item}: expected T0 and ChatGPT T3, found {len(sub)}"
    stripped = strip_opening(sub, sub.opening_words)
    ref = {"function_words": json.loads((D / "sot_style_vocab.json").read_text())["function_words"]}
    feats = stylometric_features(stripped.text.tolist(), ref)

    pr = pq.read_table(D / "rq2_full_predictions.parquet",
                       filters=[("ablation", "=", "opening_removed"), ("dataset", "=", dataset)]).to_pandas()
    pr = pr[pr.text_id.astype(str).isin(sub.text_id)]

    versions = {}
    for (_, row), (_, srow), (_, f) in zip(sub.iterrows(), stripped.iterrows(), feats.iterrows()):
        key = "T0" if row.rewriter == "original" else "chatgpt_T3"
        words = row.text.split()
        preds = {}
        for m in MODELS:
            v = pr[(pr.text_id == row.text_id) & (pr.model == m)].y_pred.astype(str).value_counts()
            preds[m] = {"label": v.index[0], "votes": int(v.iloc[0]), "of": int(v.sum())}
        versions[key] = {
            "text_id": row.text_id,
            "opening": " ".join(words[:int(row.opening_words)]),
            "rest": srow.text,
            "predictions": preds,
            "style": {"words per sentence": round(f.sent_len_mean, 1), "letters per word": round(f.word_len_mean, 1),
                      "commas per token": round(f[f"punct_{PUNCT.index(','):02d}"], 3),
                      "capitalised words": round(f.cap_rate, 3)},
            "length": {"words": int(f.n_words), "sentences": int(f.n_sentences),
                       "words per sentence": round(f.sent_len_mean, 1), "letters per word": round(f.word_len_mean, 1)},
        }
    out = {"_generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "_generator": "presentation/scripts/build_rq2_example.py", "item": a.item, "dataset": dataset,
           "true_source": sub.source_label.iloc[0], "n_style_features": len(style_columns(feats)),
           **versions}
    assert out["T0"]["predictions"]["tfidf_char"]["label"] == out["true_source"], "headline model misses this original"
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {OUT.relative_to(REPO)}")
    print(json.dumps({k: v["predictions"] for k, v in versions.items()}, indent=1))
