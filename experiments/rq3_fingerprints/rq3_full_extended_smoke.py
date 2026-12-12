"""Local smoke test for rq3_full_extended.py on a small subset of the corpus.

Two helpers; neither changes an existing script, cache or result:
  inputs     writes the two prerequisites of rq2_attribution/rq2_full.py into --derived:
             sot_sample.parquet    completer originals: all 4 primary paraphrasers reach T3 and the T0 text exists
                                   (rq1_decay/sot_analysis.ipynb §2, SCOPE = "full"); prints the count (16,682)
             sot_style_vocab.json  function-word and most-frequent-word lists fitted on 300 reference texts per
                                   dataset (the vocabulary step of rq1_decay/style_features.py, without spaCy)
  reference  executes the full-corpus cells of rq3_rewriter_fingerprint.ipynb (§5.1 and §5.2) verbatim on
             rq3_full_predictions_limitN.parquet, writing Sam's tables to --derived/reference_limitN/. The
             reproduction step of rq3_full_extended.py is then checked against Sam's own code, not a re-implementation.

Smoke run (from the repository root; ~10 min on a laptop). Pin BLAS to one thread per worker as
experiments/rq3_fingerprints/colab_rq3_fingerprint.ipynb does, or rq3_full.py's workers oversubscribe the CPU:
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  S=../Ship_of_theseus_paraphrased_copus; D=data/derived_smoke
  python experiments/rq3_fingerprints/rq3_full_extended_smoke.py inputs --derived $D --sot $S
  python experiments/rq2_attribution/rq2_full.py texts --limit 15 --derived $D --sot $S
  python experiments/rq2_attribution/rq2_full.py features --limit 15 --derived $D --sot $S --workers 4
  python experiments/rq3_fingerprints/rq3_full.py --limit 15 --derived $D --workers 4
  python experiments/rq3_fingerprints/rq3_full_extended_smoke.py reference --derived $D --limit 15
  python experiments/rq3_fingerprints/rq3_full_extended.py --derived $D --limit 15 --reference $D/reference_limit15 \
      --out $D/ext_limit15
"""
import argparse
import json
import os
import time
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent / "rq3_rewriter_fingerprint.ipynb"


def inputs(D: Path, SOT: Path, seed: int):
    from ship_of_theseus.corpus import completer_originals, load_corpus, load_reference
    from ship_of_theseus.style import reference_subset, top_function_words, top_words

    t = time.time()
    completers = completer_originals(load_corpus(SOT))
    completers.to_parquet(D / "sot_sample.parquet", index=False)
    print(f"sot_sample.parquet: {len(completers):,} completer originals on "
          f"{completers[['dataset', 'key']].drop_duplicates().shape[0]:,} articles (16,682 / 2,996 expected), "
          f"{time.time() - t:.0f}s")
    ref_sub = reference_subset(load_reference(SOT), 300, seed)
    fw, mfw = top_function_words(ref_sub.text), top_words(ref_sub.text)
    (D / "sot_style_vocab.json").write_text(json.dumps({"function_words": fw, "mfw": mfw}))
    print(f"sot_style_vocab.json: {len(fw)} function words, {len(mfw)} most frequent words")


def reference(D: Path, limit: int):
    os.environ.setdefault("MPLBACKEND", "Agg")
    nb = json.loads(NOTEBOOK.read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    setup = code[0].split("\nneed = [")[0]                   # cell 1 up to its XSum-set loading
    c51 = next(c for c in code if c.startswith("# 5.1 "))
    c52 = next(c for c in code if c.startswith("# 5.2 "))
    smoke = f'SMOKE = "_limit{limit}"'
    assert c51.count('SMOKE = ""') == 1, "notebook §5.1 changed: update this helper"
    c51 = c51.replace('SMOKE = ""', smoke, 1)
    out = D / f"reference_limit{limit}"
    out.mkdir(parents=True, exist_ok=True)
    ns = {}
    exec(compile(setup, "rq3 notebook cell 1 (setup)", "exec"), ns)
    ns.update(DERIVED=D, OUT=out, display=lambda *a, **k: None)
    ns["plt"].show = lambda *a, **k: None
    for name, src in (("5.1", c51), ("5.2", c52)):
        exec(compile(src, f"rq3 notebook §{name}", "exec"), ns)
        ns["plt"].close("all")
    print(f"Sam's §5 tables for the smoke predictions -> {out}: {sorted(p.name for p in out.glob('*.csv'))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["inputs", "reference"])
    ap.add_argument("--derived", type=Path, required=True)
    ap.add_argument("--sot", type=Path)
    ap.add_argument("--limit", type=int, default=15)
    a = ap.parse_args()
    a.derived.mkdir(parents=True, exist_ok=True)
    if a.what == "inputs":
        from ship_of_theseus.config import load_config

        cfg = load_config()
        inputs(a.derived, a.sot or cfg["paths"]["sot"], cfg["seed"])
    else:
        reference(a.derived, a.limit)
