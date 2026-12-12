"""The retained scale (1 = identical to T0, 0 = an unrelated original), its floors, and the article-clustered
bootstrap used for every RQ1 interval."""

import numpy as np
import pandas as pd

DISTANCES = {"punct_l1", "pos_jsd", "dep_jsd", "burrows_delta", "word_edit_rate"}  # 0 = identical; others: 1 = identical


def retained(score, floor, metric: str):
    """1 = identical to T0, 0 = no closer than an unrelated T0 text of the same dataset.
    Similarities: (s - floor) / (1 - floor). Distances (DISTANCES): (floor - s) / floor."""
    return (floor - score) / floor if metric in DISTANCES else (score - floor) / (1 - floor)


def t0_floor_pairs(corpus: pd.DataFrame, n_per_dataset: int = 200, seed: int = 6120) -> pd.DataFrame:
    """Unrelated T0 pairs: two originals of the same dataset from different keys (so different articles)."""
    rng = np.random.default_rng([seed, 32])
    rows = []
    for ds, part in corpus[corpus["round"] == 0].groupby("dataset"):
        part, n = part.reset_index(drop=True), 0
        while n < n_per_dataset:
            i, j = rng.choice(len(part), 2, replace=False)
            if part.key[i] != part.key[j]:
                rows.append({"dataset": ds, "ref": part.text[i], "hyp": part.text[j]})
                n += 1
    return pd.DataFrame(rows).assign(floor_id=lambda d: range(len(d)))


def bootstrap_mean_ci(df: pd.DataFrame, group_cols: list[str], value: str, cluster: str = "key",
                      n_boot: int = 1000, seed: int = 6120) -> pd.DataFrame:
    """Mean and 95% percentile CI per group, resampling clusters (keys) with replacement."""
    rng = np.random.default_rng(seed)
    rows = []
    for g, part in df.groupby(group_cols, observed=True):
        per_cluster = part.groupby(cluster)[value].agg(["sum", "count"])
        s, c = per_cluster["sum"].to_numpy(), per_cluster["count"].to_numpy()
        idx = rng.integers(0, len(s), size=(n_boot, len(s)))
        boots = s[idx].sum(axis=1) / c[idx].sum(axis=1)
        g = g if isinstance(g, tuple) else (g,)
        rows.append({**dict(zip(group_cols, g)), "mean": s.sum() / c.sum(),
                     "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5), "n": int(c.sum())})
    return pd.DataFrame(rows)
