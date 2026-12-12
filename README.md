# Multilingual Ship of Theseus

Code and results for the research paper *Multilingual Ship of Theseus: Language and Authorial Identity Decay* by
Shushruth Vijay Kallutla, Samer Ahmed and Sam Wong (CS 6120, Northeastern University, 2026).

When language models rewrite a text again and again, what remains of the original? The project has two parts, both
built on the Ship of Theseus corpus of Tripto et al.:

- **Part I, paraphrasing.** 16,682 originals from seven datasets, each paraphrased three times (T1-T3) by ChatGPT,
  PaLM, Dipper and Pegasus. We use the rewrites distributed with the corpus.
- **Part II, round-trip translation.** 3,047 XSum originals translated into Spanish or Chinese and back by Qwen3-4B,
  Gemma 3 4B, Phi-4-mini and NLLB-200 600M.

The parts use different texts, models and measures. They are reported side by side, not compared.

## Research questions

| | Question | Method |
|---|---|---|
| RQ1 | What survives repeated paraphrasing? | Lexical, semantic and style similarity to T0 on a retained scale: 1 = identical, 0 = no closer than an unrelated original |
| RQ2 | How quickly does the source category disappear? | 7-way source attribution trained on T0, shared opening removed, article-grouped 5-fold CV × 5 partitions; RSIF and length controls |
| RQ3 | Does each paraphraser leave a fingerprint? | 4-way paraphraser identification, trained on pooled T1-T3 and scored by round; cross-round, length reweighting, permutation importance, strict pairwise feature tests |
| Part II | What happens to source identity and asserted content in a round trip? | Closed- and open-set attribution, translator/pivot decomposition, sentence-level NLI against the original, name tracking, consensus selection |

## Key results

Part I at T3, all datasets pooled (retained scale for similarity; RSIF = share of the originals' above-chance
attribution macro-F1 that remains):

| Paraphraser | MPNet | Content words | Style | RSIF |
|---|---:|---:|---:|---:|
| ChatGPT | 0.86 | 0.45 | 0.45 | 21% |
| PaLM | 0.85 | 0.52 | 0.57 | 41% |
| Pegasus | 0.80 | 0.51 | 0.47 | 56% |
| Dipper | 0.68 | 0.24 | 0.36 | 28% |

- **RQ1.** Sentence-embedding similarity stays far above the unrelated-original floor while wording and punctuation
  are replaced. Most of the decay happens in the first round. Similarity does not show that facts survive.
- **RQ2.** Originals are attributed at 0.70 macro-F1 (chance 0.14). After three rounds, 55% of ChatGPT's paraphrases
  of non-OpenAI texts are attributed to OpenAI.
- **RQ3.** The fingerprint grows with every round: character n-grams identify the paraphraser at raw macro-F1 0.839,
  0.881 and 0.900 at T1-T3, and 81-88% of the gain survives length reweighting.
- **Part II.** In an open-set test, the translator is named as the author more often than the original source in
  every cell. NLI finds 7.1-11.6% of back-translated sentences contradicted by the original through Spanish and
  14.5-30.3% through Chinese. Name substitution is associated with contradiction: with translator and mismatch type
  held fixed, a changed name multiplies the odds of contradiction by 3.1 (Spanish) and 10.2 (Chinese).

## Repository

```text
src/ship_of_theseus/   shared Part I library: metrics, retained scale, attribution, stylometry
experiments/           one folder per study: rq1_decay, rq2_attribution, rq3_fingerprints,
                       round_trip_translation (Part II), translation_pilot (exploratory, not reported)
results/               reported tables and figures, by study
data/                  corpus instructions, committed caches and licensing notes
docs/                  metric definitions and the RQ2/RQ3 protocols
report/                the 7-page paper and the 23-page technical report (PDF and LaTeX)
presentation/          the final Slidev deck
tests/                 checks of research invariants and reported numbers
```

## Installation

Python 3.11 or 3.12 (tested on 3.12).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebooks]"   # add ,neural for the GPU metrics and the deck's example scripts
python -m spacy download en_core_web_sm-3.8.0 --direct
```

Then clone the corpus next to the repository as described in `data/README.md`.

## Running experiments

Run from the repository root. Each script's docstring lists its options, inputs and outputs.

```bash
SOT=../Ship_of_theseus_paraphrased_copus
pytest                                                                  # invariants and reported numbers (seconds)
python experiments/rq3_fingerprints/rq3_full_extended.py               # rewrites results/rq3_fingerprints (~2 min)
python experiments/rq2_attribution/rq2_attribution.py --sot $SOT       # RQ2 on the 200-document XSum set (~3 min)
python experiments/rq3_fingerprints/rq3_fingerprint.py --sot $SOT      # RQ3 on the XSum set (~8 min)
python experiments/rq2_attribution/rq2_full.py --limit 15 --sot $SOT   # smoke run of the full-corpus runner (~5 min)
```

- **RQ1:** run `sot_analysis.ipynb` §1-§2, then the scoring scripts in `experiments/rq1_decay/` (the semantic ones on
  a GPU through `colab_*.ipynb`), then the rest of the notebook.
- **RQ2 and RQ3, full corpus:** `rq2_full.py` (about 2 h) and `rq3_full.py` (about 1 h) run on Colab through their
  `colab_*.ipynb` runners. RQ3's predictions are committed.
- **Part II:** see `experiments/round_trip_translation/README.md`.
- **Figures:** `report/make_figures.py` redraws the paper's two figures from the committed results.

## Reproducibility

Seeds, folds, model settings and features are those of the reported runs, and `pyproject.toml` pins the libraries
that affect the classifier and lexical results. From the committed caches, the RQ3 tables and figures reproduce byte
for byte, and the RQ2 texts, RQ2 length-only scores and RQ1 lexical scores at T3 match the reported values.

Not rerun: the GPU semantic scores, the full RQ2 cross-validation and Part II, whose 1.9 GB of inputs are on the
team's Google Drive. The library versions of the Colab and cloud runs were not recorded. The bulk corpus-text files are
not distributed; `data/README.md` explains how to rebuild them and lists the remaining excerpts.

## Contributors

- Shushruth Vijay Kallutla: Part II, the round-trip translation study.
- Samer Ahmed: the attribution and fingerprint protocol used by RQ2 and RQ3, the extended RQ3 analyses, the
  translation pilot.
- Sam Wong: the Part I analysis on the full corpus, the metric standard and the shared library.

Tripto, N. I., et al. 2024. *A Ship of Theseus: Curious Cases of Paraphrasing in LLM-Generated Texts.* ACL 2024,
6608-6625. Corpus: <https://github.com/tripto03/Ship_of_theseus_paraphrased_copus>.
