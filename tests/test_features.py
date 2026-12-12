import json

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

spacy = pytest.importorskip("spacy")
try:
    spacy.load("en_core_web_sm")
except OSError:
    pytest.skip("en_core_web_sm is not installed", allow_module_level=True)

from ship_of_theseus.stylometry import style_columns, stylometric_features  # noqa: E402
from ship_of_theseus.style import UPOS, extract_style  # noqa: E402

DERIVED = ROOT / "data" / "derived"
TEXTS = DERIVED / "rq2_full_texts.parquet"


@pytest.mark.skipif(not TEXTS.exists(), reason="rebuild it: rq2_full.py texts (data/README.md)")
def test_stylometric_features_reproduce_the_committed_rq2_features():
    """The first feature chunk covers the first 20,000 texts of rq2_full_texts.parquet, in order."""
    rows = [0, 7, 19_999]
    texts = pd.read_parquet(TEXTS, columns=["text_id", "text"]).iloc[rows]
    committed = pd.read_parquet(DERIVED / "rq2_full_features.parts" / "full_text_0000.parquet").iloc[rows]
    assert committed.text_id.tolist() == texts.text_id.tolist()
    vocab = json.loads((DERIVED / "sot_style_vocab.json").read_text())
    got = stylometric_features(texts.text.tolist(), {"function_words": vocab["function_words"]})
    expected = committed.drop(columns="text_id")
    assert list(got.columns) == list(expected.columns)
    assert len(style_columns(got)) == 187
    np.testing.assert_allclose(got.to_numpy(float), expected.to_numpy(float), rtol=1e-12, equal_nan=True)


def test_rq1_style_features_have_the_expected_schema():
    fw, mfw = ["the", "of", "and"], ["the", "cat"]
    feats = extract_style(["The cat sat on the mat, quietly.", "Of mice and men!"], fw, mfw)
    cols = list(feats.columns)
    assert len(feats) == 2 and cols[-1] == "text_hash"
    assert cols[:6] == ["sent_len_mean", "sent_len_sd", "word_len_mean", "mattr", "cap_rate", "dep_depth_mean"]
    assert [c for c in cols if c.startswith("fw_")] == [f"fw_{w}" for w in fw]
    assert [c for c in cols if c.startswith("pos_")] == [f"pos_{p}" for p in UPOS]
    assert [c for c in cols if c.startswith("mfw_")] == [f"mfw_{w}" for w in mfw]
    assert len([c for c in cols if c.startswith("punct_")]) == 10
    assert any(c.startswith("deplab_") for c in cols)
