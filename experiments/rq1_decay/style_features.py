"""Background runner for the notebook's style features (spaCy is slow and its multiprocessing
deadlocks inside Jupyter on macOS). Writes data/derived/sot_style_features_v2.parquet keyed by text hash,
and the function-word and most-frequent-word lists (fitted on reference texts) to sot_style_vocab.json.
Usage: python experiments/rq1_decay/style_features.py
"""
import json
import os
import time

import pandas as pd

from ship_of_theseus.config import load_config
from ship_of_theseus.corpus import load_corpus, load_reference, text_hash
from ship_of_theseus.style import extract_style, reference_subset, top_function_words, top_words

ID = ["dataset", "source", "key"]
VARIANTS = ["chatgpt", "palm", "dipper", "pegasus(full)", "dipper(low)", "dipper(high)", "pegasus(slight)"]

if __name__ == "__main__":
    cfg = load_config()
    D = cfg["paths"]["derived"]
    corpus = load_corpus(cfg["paths"]["sot"])
    sample = pd.read_parquet(D / "sot_sample.parquet")
    floors = pd.read_parquet(D / "sot_floors.parquet")
    ref_sub = reference_subset(load_reference(cfg["paths"]["sot"]), 300, cfg["seed"])
    fw, mfw = top_function_words(ref_sub.text), top_words(ref_sub.text)

    in_sample = corpus.merge(sample, on=ID)
    in_sample = in_sample[in_sample.variant.isin(VARIANTS + ["original"])]
    texts = list(pd.unique(pd.concat([in_sample.text, floors.ref, floors.hyp, ref_sub.text])))
    # Resumable: texts already in the cache (keyed by hash) are skipped, so a larger scope reuses earlier work.
    cache = D / "sot_style_features_v2.parquet"
    done = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["text_hash"])
    known = set(done.text_hash)
    todo = [t for t in texts if text_hash(t) not in known]
    print(f"{len(texts):,} texts needed, {len(texts) - len(todo):,} cached, {len(todo):,} to parse", flush=True)
    started = time.time()
    if todo:
        feats = pd.concat([done, extract_style(todo, fw, mfw, n_process=max(1, (os.cpu_count() or 4) - 2))], ignore_index=True)
        feats.to_parquet(cache, index=False)
    (D / "sot_style_vocab.json").write_text(json.dumps({"function_words": fw, "mfw": mfw}))
    print(f"style features for {len(todo):,} new texts in {time.time() - started:.0f}s", flush=True)
