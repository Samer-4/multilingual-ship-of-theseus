"""Extract the text-free files from Samer's branch that the paraphrase-only RQ2/RQ3 analyses need.

Samer's XSum document set (200 T0 documents, 31 articles) and his classifier protocol are reused for the small-set
paraphrase analyses. Nothing here touches his translations: the translation analysis lives in `Samer/` and is not
compared with the paraphrase analysis.
  samer_items.csv                item manifest: his 200 XSum T0 documents -> (item_id, article_id, source_label)
  samer_reference_lists.json     his stylometric reference lists (function words, most frequent words)
  samer_text_features.parquet    his per-text features   } used only to check that pilot.attribution reproduces
  samer_rq2_predictions.parquet  his RQ2 predictions     } his classifiers exactly on the T0 originals
  samer_rq2_splits.csv           his article folds       } (rq2_source_attribution.ipynb §1)
Takes seconds.
Usage: python scripts/import_samer_files.py [--branch origin/feature/sam-experiments] [--derived DIR]
"""
import argparse
import subprocess
from pathlib import Path

from pilot.config import ROOT, load_config

FILES = {"samer_items.csv": "Sam/data/manifests/xsum_madlad200_ids.csv",
         "samer_reference_lists.json": "Sam/results/research/shared_features/reference_lists.json",
         "samer_text_features.parquet": "Sam/results/research/shared_features/text_features.parquet",
         "samer_rq2_predictions.parquet": "Sam/results/research/rq2/predictions.parquet",
         "samer_rq2_splits.csv": "Sam/results/research/rq2/splits.csv"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="origin/feature/sam-experiments")
    ap.add_argument("--derived", type=Path)
    a = ap.parse_args()
    D = a.derived or load_config()["paths"]["derived"]
    for name, path in FILES.items():
        blob = subprocess.run(["git", "show", f"{a.branch}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout
        (D / name).write_bytes(blob)
        print(f"{name}: {len(blob) / 1e3:.0f} kB from {a.branch}:{path}", flush=True)
