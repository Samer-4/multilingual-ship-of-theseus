"""RQ2 full-corpus confusion counts (true source x predicted source), from rq2_full.py's out-of-fold predictions.

    python experiments/rq2_attribution/rq2_confusion.py   # seconds -> results/rq2_attribution/full_confusion.csv

One row per (dataset, model, ablation, rewriter, stage, true, predicted) with the count pooled over the 5 repeats,
for the headline model (char n-grams) and text variant (shared opening removed).
"all" pools the 7 datasets, as full_scores.csv does. Used by the presentation's RQ2 protocol slide.
"""
import pandas as pd
import pyarrow.parquet as pq

from ship_of_theseus.config import load_config

cfg = load_config()
D = cfg["paths"]["derived"]
OUT = cfg["paths"]["results"] / "rq2_attribution" / "full_confusion.csv"

cols = ["dataset", "model", "ablation", "rewriter", "stage", "y_true", "y_pred"]
pr = pq.read_table(D / "rq2_full_predictions.parquet", columns=cols).to_pandas()
pr = pr[(pr["model"] == "tfidf_char") & (pr["ablation"] == "opening_removed")]  # the headline model and variant
keys = ["model", "ablation", "rewriter", "stage", "y_true", "y_pred"]
per = pr.groupby(["dataset", *keys], observed=True).size().rename("count").reset_index()
pooled = pr.groupby(keys, observed=True).size().rename("count").reset_index().assign(dataset="all")
out = pd.concat([pooled, per], ignore_index=True).rename(columns={"y_true": "true", "y_pred": "predicted"})
out[["dataset", *keys[:4], "true", "predicted", "count"]].to_csv(OUT, index=False)
print(f"{len(out):,} rows -> {OUT}")
