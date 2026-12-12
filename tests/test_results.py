"""The committed result files have the expected structure and back the headline numbers of the papers."""
import json

import pandas as pd
import pytest

from conftest import ROOT
from ship_of_theseus.attribution import macro_f1, rsif

RESULTS = ROOT / "results"
PARAPHRASERS = ["chatgpt", "palm", "dipper", "pegasus(full)"]


def test_rq1_retained_similarity_at_t3():
    curves = pd.read_csv(RESULTS / "rq1_decay" / "decay_curves.csv")
    assert {"variant", "round", "mean", "ci_low", "ci_high", "n", "metric"} <= set(curves.columns)
    t3 = curves[(curves["round"] == 3) & curves.variant.isin(PARAPHRASERS)].set_index(["metric", "variant"])["mean"]
    assert t3["mpnet_cosine"].round(2).agg(["min", "max"]).tolist() == [0.68, 0.86]
    assert t3["word_retention"].round(2).agg(["min", "max"]).tolist() == [0.24, 0.52]


def test_rq2_source_attribution_and_rsif():
    s = pd.read_csv(RESULTS / "rq2_attribution" / "full_scores.csv")
    char = s[(s.dataset == "all") & (s.model == "tfidf_char") & (s.ablation == "opening_removed")]
    t0 = char[char.rewriter == "original"].macro_f1.item()
    assert round(t0, 2) == 0.70
    t3 = char[char.stage == "T3"].set_index("rewriter")
    assert rsif(t3.macro_f1, t0, 1 / 7).round(2).to_dict() == {"chatgpt": 0.21, "dipper": 0.28, "palm": 0.41,
                                                               "pegasus(full)": 0.56}
    pd.testing.assert_series_equal(rsif(t3.macro_f1, t0, 1 / 7), t3.retained, check_names=False)


def test_rq3_identification_by_round_and_length_reweighting():
    main = pd.read_csv(RESULTS / "rq3_fingerprints" / "full_scores_main.csv")
    char = main[(main.dataset == "all") & (main.model == "tfidf_char")].set_index("stage")
    assert char.macro_f1.round(3)[["T1", "T2", "T3"]].tolist() == [0.839, 0.881, 0.900]
    assert char.corrected.round(3)[["T1", "T2", "T3"]].tolist() == [0.785, 0.841, 0.866]
    length = pd.read_csv(RESULTS / "rq3_fingerprints" / "full_ext_length_comparison.csv")
    pooled = length[length.dataset == "all"].set_index("model")
    kept = (pooled.matched_gain / pooled.gain).round(2)
    assert kept[["tfidf_char", "tfidf_word", "stylometric"]].tolist() == [0.88, 0.87, 0.83]


def test_rq3_reproduction_gate_and_distinctive_features():
    repro = pd.read_csv(RESULTS / "rq3_fingerprints" / "full_ext_reproduction.csv")
    assert len(repro) == 7 and (repro.status == "match").all()
    assert not repro.reference.str.startswith("/").any()
    fp = pd.read_csv(RESULTS / "rq3_fingerprints" / "full_ext_fingerprints.csv")
    counts = fp[fp.distinctive].groupby("class").size().reindex(PARAPHRASERS, fill_value=0)
    assert counts.to_dict() == {"chatgpt": 21, "palm": 0, "dipper": 29, "pegasus(full)": 34}


def test_rq3_scores_recompute_from_the_committed_predictions():
    p = pd.read_parquet(ROOT / "data" / "derived" / "rq3_full_predictions.parquet",
                        columns=["experiment", "model", "stage", "y_true", "y_pred"])
    p = p[p.experiment == "main"]
    main = pd.read_csv(RESULTS / "rq3_fingerprints" / "full_scores_main.csv")
    expected = main[main.dataset == "all"].set_index(["model", "stage"]).macro_f1
    for (model, stage), part in p.groupby(["model", "stage"], observed=True):
        got = macro_f1(part.y_true.astype(str).to_numpy(), part.y_pred.astype(str).to_numpy(), PARAPHRASERS)
        assert got == pytest.approx(expected[(model, stage)], abs=1e-12)


def test_round_trip_contradiction_rates():
    extras = json.loads((RESULTS / "round_trip_translation" / "report_extras.json").read_text())
    cells = extras["added_contradicted_omitted"]["cells"]
    contradicted = {c: round(100 * v["contradicted"]["est"], 1) for c, v in cells.items()}
    assert extras["added_contradicted_omitted"]["n_texts"] == 3019
    assert contradicted["Qwen3-4B·es"] == 7.1 and contradicted["NLLB-600M·zh"] == 30.3
