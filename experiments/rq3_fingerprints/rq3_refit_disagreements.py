"""Where do refit stylometric models disagree with Sam's held-out RQ3 predictions, and why?

rq3_full_extended.py step 5 refits Sam's stylometric fold models (same cohort builder, article folds, columns and
pipeline as experiments/rq3_fingerprints/rq3_full.py) and requires them to reproduce his held-out predictions (>= 99.9%). On Sam's
full-corpus files that agreement is 99.9835%: 33 of 200,184 texts. This script refits the same 35 fold models
(7 datasets x 5 folds x 1 repeat), without the permutations, and records for every held-out text the refit
prediction and the refit model's top-1 minus top-2 class probability (the decision margin). A disagreement with a
tiny margin is a near-tie that a different BLAS / platform can flip; a disagreement with a large margin would point to
a different model or data.

Outputs (text-free) in --out:
  full_ext_refit_disagreements.csv       one row per disagreeing text: ids, dataset, fold, round, true label,
                                         Sam's prediction, refit prediction, refit top-1 probability and margin
  full_ext_refit_disagreements.json      agreement, counts per dataset/fold, margin summaries, library versions

Usage (~25 s with 4 workers):
  python experiments/rq3_fingerprints/rq3_refit_disagreements.py [--derived data/derived] [--out results/rq3_fingerprints] [--workers 4]
"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                                  # one BLAS thread per worker, as step 5
import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402

from ship_of_theseus.attribution import article_folds, make_model  # noqa: E402
from ship_of_theseus.config import load_config  # noqa: E402
from ship_of_theseus.stylometry import style_columns  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq3_full import build_pool                                     # noqa: E402  Sam's cohort builder

G = {}


def fold_job(job):
    """Refit one fold model exactly as rq3_full_extended.fold_job does; held-out predictions and margins."""
    d, r, k = job
    part = G["pool"][G["pool"].dataset == d]
    folds = article_folds(set(part.article_id), 5, G["seed"] + r)    # as grouped_cv: all articles of the pool
    f = part.article_id.map(folds)
    tr, te = part[f != k], part[f == k]
    _, est = make_model("stylometric")
    est.fit(tr[G["cols"]].to_numpy(float), tr.rewriter.to_numpy())
    X = te[G["cols"]].to_numpy(float)
    P = np.sort(est.predict_proba(X), axis=1)
    return pd.DataFrame({"text_id": te.text_id.to_numpy(), "dataset": d, "repeat": r, "fold": k,
                         "y_refit": est.predict(X), "p_top": P[:, -1], "margin": P[:, -1] - P[:, -2],
                         "n_iter": int(np.max(est.named_steps["clf"].n_iter_))})


def versions():
    import scipy
    import sklearn
    try:
        from threadpoolctl import threadpool_info
        blas = sorted({f"{i.get('internal_api')} {i.get('version')}" for i in threadpool_info()
                       if i.get("user_api") == "blas"})
    except Exception:                                                # noqa: BLE001
        blas = []
    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "blas": blas}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args()
    cfg = load_config()
    D = a.derived or cfg["paths"]["derived"]
    OUT = a.out or cfg["paths"]["results"] / "rq3_fingerprints"
    OUT.mkdir(parents=True, exist_ok=True)

    meta = pd.read_parquet(D / "rq2_full_texts_meta.parquet")
    parts = sorted((D / "rq2_full_features.parts").glob("full_text_*.parquet"))
    feats = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    assert len(feats) == len(meta), "RQ2 full_text features incomplete"
    pool = build_pool(meta, feats)
    G.update(pool=pool, cols=style_columns(pool), seed=cfg["seed"])
    fp = pd.read_parquet(D / "rq3_full_predictions.parquet")
    sty = fp[(fp.experiment == "main") & (fp.model == "stylometric") & (fp.dataset != "all")]
    jobs = [(d, r, k) for d in sorted(pool.dataset.unique()) for r in sorted(sty.repeat.unique()) for k in range(5)]
    with mp.get_context("fork").Pool(a.workers) as p:
        res = pd.concat(p.map(fold_job, jobs), ignore_index=True)

    j = res.merge(sty.assign(text_id=sty.text_id.astype(str))[["text_id", "repeat", "article_id", "stage", "y_true",
                                                               "y_pred"]],
                  on=["text_id", "repeat"], validate="1:1")
    j["y_pred"], j["y_true"] = j.y_pred.astype(str), j.y_true.astype(str)
    j["agree"] = j.y_refit == j.y_pred
    dis = j[~j.agree].sort_values(["dataset", "fold", "margin"])
    cols = ["text_id", "article_id", "dataset", "repeat", "fold", "stage", "y_true", "y_pred", "y_refit", "p_top",
            "margin"]
    dis[cols].rename(columns={"y_pred": "y_pred_sam"}).to_csv(OUT / "full_ext_refit_disagreements.csv", index=False)
    mmax = float(dis.margin.max()) if len(dis) else 0.0
    summary = {
        "n_texts": int(len(j)), "n_expected": int(len(sty)), "agreement": float(j.agree.mean()),
        "n_disagree": int((~j.agree).sum()),
        "by_dataset_fold": {f"{d}/fold{k}": int(n) for (d, k), n in dis.groupby(["dataset", "fold"]).size().items()},
        "by_stage": {k: int(v) for k, v in dis.stage.value_counts().sort_index().items()},
        "margin_all_median": float(j.margin.median()),
        "margin_disagreeing_median": float(dis.margin.median()) if len(dis) else None,
        "margin_disagreeing_max": mmax,
        "share_of_all_texts_with_margin_le_max_disagreeing": float((j.margin <= mmax).mean()),
        "disagreements_sam_correct": int((dis.y_pred == dis.y_true).sum()),
        "disagreements_refit_correct": int((dis.y_refit == dis.y_true).sum()),
        "lbfgs_iterations_max": int(res.n_iter.max()), "lbfgs_max_iter_setting": 5000,
        "environment_of_this_refit": versions(),
        "note": "Sam's predictions were produced on a GCP VM (2026-12-02); his library versions are not recorded in "
                "the committed files, so the platform difference cannot be pinned to one library.",
    }
    (OUT / "full_ext_refit_disagreements.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "environment_of_this_refit"}, indent=2))
    print("environment:", summary["environment_of_this_refit"])
