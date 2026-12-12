"""The Ship of Theseus corpus: loading, the completer cohort, text pairs and text ids."""

from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ["cmv", "eli5", "sci_gen", "tldr", "wp", "xsum", "yelp"]


PARAPHRASERS = ["chatgpt", "palm", "dipper", "pegasus(full)"]   # the four primary paraphrasers


def load_corpus(sot_dir: Path, datasets=DATASETS) -> pd.DataFrame:
    """Long table of every text: dataset, source, key, variant, round (0 = original), text."""
    frames = []
    for ds in datasets:
        d = pd.read_csv(Path(sot_dir) / f"paraphrased_datasets/{ds}_paraphrased.csv")
        d["dataset"] = ds
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["text"] = d.text.astype(str)
    d["round"] = np.where(d.version_name == "original", 0, d.version_name.str.count("_") + 1)
    d["variant"] = np.where(d.version_name == "original", "original", d.version_name.str.split("_").str[0])
    return d[["dataset", "source", "key", "variant", "round", "version_name", "text"]]


def load_reference(sot_dir: Path, datasets=DATASETS) -> pd.DataFrame:
    frames = []
    for ds in datasets:
        d = pd.read_csv(Path(sot_dir) / f"train_datasets/{ds}_train.csv")
        d["dataset"] = ds
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["text"] = d.text.astype(str)
    return d[["dataset", "source", "key", "text"]]


def completer_originals(corpus: pd.DataFrame, paraphrasers=PARAPHRASERS) -> pd.DataFrame:
    """(dataset, source, key) of every original that all `paraphrasers` carry to T3 and that has a T0 text."""
    ids = ["dataset", "source", "key"]
    chains = corpus[corpus["round"] > 0]
    reach_t3 = chains[(chains["round"] == 3) & chains.variant.isin(paraphrasers)].groupby(ids).variant.nunique()
    completers = reach_t3[reach_t3 == len(paraphrasers)].reset_index()[ids]
    # One chain (xsum / OpenAI / xsum-492) has all its paraphrases but no T0 text in the corpus.
    return completers.merge(corpus.loc[corpus["round"] == 0, ids], on=ids)


def text_hash(text: str) -> str:
    import hashlib

    return hashlib.sha1(text.encode()).hexdigest()


PAIR_KEYS = ["dataset", "source", "key", "variant", "round", "kind"]


def build_pairs(corpus: pd.DataFrame, sample: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    """Cumulative (T0 vs Tn) and step (Tn-1 vs Tn) pairs for the originals in `sample`, built with merges."""
    ids = ["dataset", "source", "key"]
    t0 = corpus[corpus["round"] == 0].set_index(ids).text.rename("t0")
    c = (corpus[(corpus["round"] > 0) & corpus.variant.isin(variants)].merge(sample[ids], on=ids)
         .join(t0, on=ids)[ids + ["variant", "round", "t0", "text"]])
    cumulative = c.rename(columns={"t0": "ref", "text": "hyp"}).assign(kind="cumulative")
    prev = c[ids + ["variant", "round", "text"]].assign(round=lambda d: d["round"] + 1).rename(columns={"text": "ref"})
    step = (c[c["round"] > 1].merge(prev, on=ids + ["variant", "round"])[ids + ["variant", "round", "ref", "text"]]
            .rename(columns={"text": "hyp"}).assign(kind="step"))
    pairs = pd.concat([cumulative, step], ignore_index=True)[PAIR_KEYS + ["ref", "hyp"]]
    pairs = pairs.sort_values(PAIR_KEYS).reset_index(drop=True)
    assert not pairs.duplicated(PAIR_KEYS).any()
    assert pairs[["ref", "hyp"]].notna().all().all(), "an original in `sample` has no T0 text in the corpus"
    return pairs
