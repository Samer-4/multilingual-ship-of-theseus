import numpy as np
import pandas as pd
import pytest

from ship_of_theseus.corpus import completer_originals
from ship_of_theseus.retention import bootstrap_mean_ci, retained, t0_floor_pairs


def test_retained_scale_is_one_at_t0_and_zero_at_the_floor():
    assert retained(1.0, 0.2, "bleu") == pytest.approx(1)
    assert retained(0.2, 0.2, "bleu") == pytest.approx(0)
    assert retained(0.6, 0.2, "bleu") == pytest.approx(0.5)
    # distances: 0 = identical
    assert retained(0.0, 0.4, "pos_jsd") == pytest.approx(1)
    assert retained(0.4, 0.4, "pos_jsd") == pytest.approx(0)
    assert retained(0.2, 0.4, "word_edit_rate") == pytest.approx(0.5)
    np.testing.assert_allclose(retained(pd.Series([0.2, 1.0]), pd.Series([0.2, 0.2]), "mpnet_cosine"), [0, 1])


def toy_corpus():
    rows = []
    for ds in ("xsum", "yelp"):
        for key in range(12):
            for src in ("Human", "OpenAI"):
                rows.append({"dataset": ds, "source": src, "key": f"{ds}-{key}", "variant": "original", "round": 0,
                             "text": f"{ds}|{ds}-{key}|{src}"})
    return pd.DataFrame(rows)


def test_floor_pairs_are_unrelated_originals_of_the_same_dataset():
    corpus = toy_corpus()
    floors = t0_floor_pairs(corpus, 30, 6120)
    assert floors.groupby("dataset").size().eq(30).all()
    ref, hyp = floors.ref.str.split("|", expand=True), floors.hyp.str.split("|", expand=True)
    assert (ref[0] == floors.dataset).all() and (hyp[0] == floors.dataset).all()
    assert (ref[1] != hyp[1]).all()
    pd.testing.assert_frame_equal(floors, t0_floor_pairs(corpus, 30, 6120))


def test_bootstrap_resamples_articles_not_texts():
    df = pd.DataFrame({"variant": "v", "key": ["k1"] * 9 + ["k2"], "x": [1.0] * 9 + [0.0]})
    row = bootstrap_mean_ci(df, ["variant"], "x").iloc[0]
    assert row["mean"] == pytest.approx(0.9) and row["n"] == 10
    # with two articles a resample holds k1 twice, k2 twice or one of each: the mean is 1, 0 or 0.9
    assert row.ci_low == pytest.approx(0) and row.ci_high == pytest.approx(1)
    single = bootstrap_mean_ci(df[df.key == "k1"], ["variant"], "x").iloc[0]
    assert single.ci_low == single.ci_high == single["mean"] == pytest.approx(1)


def test_completer_originals_need_t3_from_every_paraphraser_and_a_t0_text():
    rows = [("a", "Human", "k1", "original", 0), ("a", "Human", "k2", "original", 0)]
    rows += [("a", "Human", "k1", p, 3) for p in ("chatgpt", "palm", "dipper", "pegasus(full)")]
    rows += [("a", "Human", "k2", p, 3) for p in ("chatgpt", "palm", "dipper")]          # PaLM-style attrition
    rows += [("a", "OpenAI", "k1", p, 3) for p in ("chatgpt", "palm", "dipper", "pegasus(full)")]   # no T0 text
    corpus = pd.DataFrame(rows, columns=["dataset", "source", "key", "variant", "round"])
    assert completer_originals(corpus).to_dict("records") == [{"dataset": "a", "source": "Human", "key": "k1"}]
