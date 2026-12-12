import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from ship_of_theseus.attribution import (LENGTH_COLS, article_folds, chance_corrected, grouped_cv, macro_f1, rsif,
                                         scores, scores_fast, shared_opening_lengths, strip_opening)

LABELS = ["a", "b", "c"]


def synthetic_texts(n_articles=30, seed=0):
    """Every article has one T0 text per source and one rewrite of each; features carry a weak label signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(n_articles):
        for src in LABELS:
            for stage in ("T0", "T1"):
                rows.append({"text_id": f"{a}|{src}|{stage}", "item_id": f"{a}|{src}", "article_id": f"art{a}",
                             "source_label": src, "rewriter": "original" if stage == "T0" else "p", "stage": stage,
                             **dict(zip(LENGTH_COLS, rng.normal(LABELS.index(src), 1.0, len(LENGTH_COLS))))})
    return pd.DataFrame(rows)


def test_article_folds_partition_articles_deterministically():
    articles = [f"art{i}" for i in range(23)]
    folds = article_folds(articles + articles[:5], 5, 6120)
    assert set(folds) == set(articles)
    sizes = np.bincount(list(folds.values()))
    assert sizes.max() - sizes.min() <= 1
    assert folds == article_folds(list(reversed(articles)), 5, 6120)
    assert folds != article_folds(articles, 5, 6121)


def test_grouped_cv_never_trains_on_a_test_article():
    df = synthetic_texts()
    t0 = df[df.stage == "T0"]
    trained_on = []

    def record(train):
        trained_on.append(set(train.article_id))
        return train

    preds = grouped_cv(t0, {"T0": t0, "T1": df[df.stage == "T1"]}, "source_label", "length_only", cols=LENGTH_COLS,
                       repeats=2, train_filter=record)
    assert len(trained_on) == 2 * 5
    for (r, k), part in preds.groupby(["repeat", "fold"]):
        assert not trained_on[r * 5 + k] & set(part.article_id)
    assert preds.groupby(["repeat", "text_id"]).size().eq(1).all()
    assert preds.groupby("repeat").text_id.nunique().eq(len(df)).all()


def test_macro_f1_matches_sklearn_including_a_never_predicted_class():
    rng = np.random.default_rng(1)
    y_true, y_pred = rng.choice(LABELS, 500), rng.choice(LABELS[:2], 500)
    expected = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    assert macro_f1(y_true, y_pred, LABELS) == pytest.approx(expected)


def test_scores_fast_has_the_same_point_estimates_as_scores():
    rng = np.random.default_rng(2)
    n = 600
    preds = pd.DataFrame({"group": rng.choice(["x", "y"], n), "repeat": rng.integers(0, 3, n),
                          "article_id": rng.integers(0, 40, n).astype(str), "text_id": np.arange(n).astype(str),
                          "y_true": rng.choice(LABELS, n)})
    preds["y_pred"] = np.where(rng.random(n) < 0.6, preds.y_true, rng.choice(LABELS, n))
    slow = scores(preds, ["group"], LABELS, n_boot=200).set_index("group")
    fast = scores_fast(preds, ["group"], LABELS, n_boot=200).set_index("group")
    for col in ("macro_f1", "macro_f1_sd", "accuracy", "accuracy_sd", "n_texts", "n_articles"):
        np.testing.assert_allclose(fast[col], slow[col])
    assert ((fast.macro_f1_ci_low <= fast.macro_f1) & (fast.macro_f1 <= fast.macro_f1_ci_high)).all()


def test_rsif_and_chance_correction():
    assert rsif(0.70, 0.70, 1 / 7) == pytest.approx(1)
    assert rsif(1 / 7, 0.70, 1 / 7) == pytest.approx(0)
    assert rsif(0.456191, 0.698208, 1 / 7) == pytest.approx(0.564, abs=1e-3)   # Pegasus T3 in the paper: 56%
    assert chance_corrected(0.25, 4) == pytest.approx(0)
    assert chance_corrected(1.0, 4) == pytest.approx(1)
    assert chance_corrected(0.839071, 4) == pytest.approx(0.785, abs=1e-3)      # char n-grams T1 in the paper


def test_shared_opening_is_measured_within_an_article_and_removed():
    df = pd.DataFrame({"article_id": ["a", "a", "a", "b"], "rewriter": "original", "stage": "T0",
                       "text": ["the cat sat on the mat", "the cat sat by a sofa", "dogs bark", "the cat sat"]})
    n = shared_opening_lengths(df)
    assert n.tolist() == [3, 3, 0, 0]
    assert strip_opening(df, n).text.tolist() == ["on the mat", "by a sofa", "dogs bark", "the cat sat"]
