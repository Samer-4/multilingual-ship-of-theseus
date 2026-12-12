# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CS 6120 (Northeastern) NLP research on what survives when language models rewrite a text again and again. Two
separately designed pathways on the Ship of Theseus (SoT) corpus of Tripto et al. (7 datasets: `cmv, eli5, sci_gen,
tldr, wp, xsum, yelp`; rounds T0-T3):

- **Part I, paraphrasing** (RQ1-RQ3): the corpus' ChatGPT, PaLM, Dipper and Pegasus rewrites.
  Code: `src/ship_of_theseus/` and `experiments/rq{1,2,3}_*`.
- **Part II, round-trip translation**: 4 translators × 2 pivots on 3,047 XSum texts.
  Code: `experiments/round_trip_translation/` (Colab notebooks; they do not import the package).

The two pathways are reported side by side, not as a controlled comparison: Part I results are never pooled,
plotted or tabulated with Part II results. (Part II uses the corpus' ChatGPT paraphrase as a reference rewriter by
design; see its README.)
`experiments/translation_pilot/` is an earlier three-translator study that is not in the papers. Its library
(`sot_research`) and generation pipeline live on the branch `feature/sam-experiments`.

## Where to run compute

**Anything expected to take more than 10 minutes must run on Google Colab (the user has Colab Pro), not locally.**
Estimate the runtime first, for example by timing a `--limit` run. Runners keep their caches on Drive so a disconnect
only means re-running cells (pattern: `experiments/rq1_decay/colab_semantic_scoring.ipynb`). Smoke tests and
assembling results from cached scores stay local.

## Setup

```bash
pip install -e ".[dev,notebooks]"         # Python 3.11-3.12; add ,neural for BERTScore/MPNet/E5
python -m spacy download en_core_web_sm-3.8.0 --direct
pytest
```

Run everything from the repository root. `ship_of_theseus.config.load_config()` reads `config.yaml` and resolves its
paths against `ROOT`, the folder that holds `src/`. An editable install from another worktree points `ROOT` there, so
reinstall in each worktree. The corpus is cloned next to the repo (`data/README.md`). `data/` is ignored except the
caches listed in `data/README.md`. Final tables and figures go to `results/<experiment>/`.

## Layout

- `src/ship_of_theseus/`: `corpus` (loading, completer cohort, pairs), `lexical`, `semantic`, `style` (RQ1 style
  score), `information`, `retention` (retained scale, floors, article bootstrap), `attribution` (models, folds,
  grouped CV, scoring, RSIF, chance correction) and `stylometry` (Samer's 187 classifier features, ported verbatim).
- `experiments/rq1_decay/`: `sot_analysis.ipynb` writes `data/derived/sot_sample.parquet` and `sot_floors.parquet`;
  the scripts compute the slow scores into resumable caches; the notebook assembles the tables.
- `experiments/rq2_attribution/`, `experiments/rq3_fingerprints/`: `rq2_full.py` and `rq3_full.py` are the full-corpus
  runners (Colab); `rq3_full_extended.py` is the extended RQ3 analysis from cached predictions (~2 min, local);
  `rq2_attribution.py` and `rq3_fingerprint.py` run Samer's 200-document XSum set.
- `docs/`: the metric standard and the RQ2/RQ3 protocols. Follow them; deviations must be documented there.
- `presentation/`: the delivered deck. Do not change it beyond path fixes in its data scripts.
- `report/`: the final papers. Do not edit them.

## Gotchas

- RQ1 style features (`style.py`) and the classifier features (`stylometry.py`) look alike but differ on purpose
  (word pattern, punctuation list, sentence length). Don't merge them.
- `bootstrap_mean_ci` and `scores_fast` draw one random stream across all groups in groupby order. Changing the groups
  (dropping a variant, renaming the pooled label `all`) moves published CIs even when point estimates are unchanged.
- spaCy `n_process > 1` deadlocks inside Jupyter on macOS: run feature extraction through the scripts.
- `score_lexical_chunked` stays chunked: passing 500k+ pairs to `pool.map` at once runs out of memory.
- The statistical unit is the original article. Bootstraps resample articles; classifier folds are grouped by article.
- Invalid generations are kept as attrition, never repaired or fed into a later round.
- Qwen pilot results are normalized *change* scores (lower = more preserved); MADLAD results are *preservation* scores.
- Notebooks are live documents in Jupyter. Edit and run them through the Jupyter MCP tools, not by writing the
  `.ipynb` JSON directly. They carry their executed outputs: keep them.
