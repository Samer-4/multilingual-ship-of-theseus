"""Lexical ("planks") scores: BLEU, ROUGE, content-word retention, chrF and word edit rate."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .corpus import PAIR_KEYS

WORD = re.compile(r"[A-Za-z]+(?:'[a-z]+)?")


_ROUGE = None


def lexical_scores(ref: str, hyp: str, stopwords: frozenset) -> dict:
    """BLEU (sentence, exp smoothing), ROUGE-1/2/L F1 (stemmed), content-word type retention; all 0-1."""
    global _ROUGE
    import sacrebleu
    from rouge_score import rouge_scorer

    if _ROUGE is None:
        _ROUGE = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r = _ROUGE.score(ref, hyp)
    ref_words = {w.lower() for w in WORD.findall(ref)} - stopwords
    hyp_words = {w.lower() for w in WORD.findall(hyp)}
    return {
        "bleu": sacrebleu.sentence_bleu(hyp, [ref], smooth_method="exp").score / 100,
        "rouge1": r["rouge1"].fmeasure, "rouge2": r["rouge2"].fmeasure, "rougeL": r["rougeL"].fmeasure,
        "word_retention": len(ref_words & hyp_words) / len(ref_words) if ref_words else np.nan,
    }


def extra_lexical_scores(ref: str, hyp: str) -> dict:
    """chrF (sacrebleu CHRF defaults: char order 6, beta 2) / 100; word edit rate = word-level Levenshtein
    distance over whitespace tokens / ref words (can exceed 1); exact equality of the stripped texts."""
    import sacrebleu
    from rapidfuzz.distance import Levenshtein

    r, h = ref.split(), hyp.split()
    return {"chrf": sacrebleu.sentence_chrf(hyp, [ref]).score / 100,
            "word_edit_rate": Levenshtein.distance(r, h) / max(len(r), 1),
            "exact_equal": float(ref.strip() == hyp.strip())}


def score_lexical_chunked(pairs: pd.DataFrame, out_path: Path, workers: int = 6, chunk: int = 20_000,
                          fn=None) -> pd.DataFrame:
    """Lexical scores in bounded-memory chunks (pool.map pickles every task up front, so feeding it 500k+
    text pairs at once exhausts memory). Each chunk is saved to a parts folder, so the run resumes."""
    import time
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    out_path = Path(out_path)
    parts_dir = out_path.with_suffix(".parts")
    parts_dir.mkdir(exist_ok=True)
    fn = fn or partial(lexical_scores, stopwords=frozenset(ENGLISH_STOP_WORDS))
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, start in enumerate(range(0, len(pairs), chunk)):
            part = parts_dir / f"part_{i:04d}.parquet"
            if part.exists():
                continue
            frame = pairs.iloc[start:start + chunk]
            rows = list(pool.map(fn, frame.ref, frame.hyp, chunksize=200))
            pd.concat([frame[PAIR_KEYS].reset_index(drop=True), pd.DataFrame(rows)], axis=1).to_parquet(part, index=False)
            print(f"lexical chunk {i + 1}/{-(-len(pairs) // chunk)} done, {time.time() - started:.0f}s", flush=True)
    lex = pd.concat([pd.read_parquet(p) for p in sorted(parts_dir.glob("part_*.parquet"))], ignore_index=True)
    assert len(lex) == len(pairs), "lexical parts don't cover all pairs"
    lex.to_parquet(out_path, index=False)
    return lex
