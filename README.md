# Multilingual Ship of Theseus

Code, results and papers for *Multilingual Ship of Theseus: Language and Authorial Identity Decay* (Shushruth Vijay
Kallutla, Samer Ahmed, Sam Wong; CS 6120, Northeastern University, 2026).

When language models rewrite a text again and again, what remains of the original? We study two separately designed
pathways on the Ship of Theseus corpus of Tripto et al.:

- **Part I, repeated paraphrasing.** 16,682 originals from seven datasets, each paraphrased three times (T1 to T3) by
  ChatGPT, PaLM, Dipper and Pegasus. These are the published rewrites; nothing is regenerated.
- **Part II, round-trip translation.** 3,047 XSum originals translated into a pivot language and back once by four
  translators (Qwen3-4B, Gemma 3 4B, Phi-4-mini, NLLB-200 600M) through Spanish and Chinese.

The two parts differ in texts, rewriting systems, measures and protocols. They are reported side by side, not as a
controlled comparison, and the code keeps them apart.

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
  are replaced, and most of the decay happens in the first round. Similarity is not evidence that facts survive.
- **RQ2.** Originals are attributed at 0.70 macro-F1 (chance 0.14). After three rounds, 55% of ChatGPT's paraphrases of
  non-OpenAI texts are attributed to OpenAI.
- **RQ3.** The fingerprint strengthens with every round: character n-grams identify the paraphraser at raw macro-F1
  0.839, 0.881 and 0.900 at T1-T3. 81-88% of the linguistic models' gain survives length reweighting. The frozen
  stylometric classifier relies most on part-of-speech, dependency and function-word features.
- **Part II.** In an open-set test, the translator is named as the author more often than the original source in
  every cell. NLI judges 7.1-11.6% of back-translated sentences contradicted by the original through Spanish and
  14.5-30.3% through Chinese, largely through replaced names. Averaged over 18 change metrics, the pivot explains
  42.8% of the within-text variation and the translator 2.1%.

## Repository structure

```text
src/ship_of_theseus/      shared library for Part I
  corpus.py               corpus loading, completer cohort, text pairs
  lexical.py semantic.py  RQ1 lexical and semantic scores (BERTScore, MPNet, E5)
  style.py                RQ1 style features and the combined style score
  information.py          entity, number and quantity recall
  retention.py            retained scale, unrelated-original floors, article-clustered bootstrap
  attribution.py          RQ2/RQ3 models, article folds, grouped CV, scoring, RSIF, chance correction
  stylometry.py           the 187 stylometric classifier features
experiments/
  rq1_decay/              RQ1 notebook, scoring scripts, Colab runners
  rq2_attribution/        RQ2 runners and notebook
  rq3_fingerprints/       RQ3 runners, extended analysis and notebook
  round_trip_translation/ Part II notebooks and scripts (Colab), with the earlier Qwen-Spanish run
  translation_pilot/      an earlier three-translator study, not in the papers
results/<experiment>/     final tables and figures
data/                     corpus instructions and committed caches (data/README.md)
docs/                     metric standard and the RQ2/RQ3 protocols
report/                   7-page submission and 23-page extended report (PDF and LaTeX)
presentation/             the final Slidev deck
tests/                    research invariants and result checks
```

## Installation

Python 3.11 or 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebooks]"             # add ,neural for BERTScore, MPNet and E5 (GPU)
python -m spacy download en_core_web_sm-3.8.0 --direct
```

Then clone the corpus next to the repository as described in `data/README.md`.

## Running experiments

Run from the repository root. Each script's docstring lists its options, inputs, outputs and runtime. Scripts read
the corpus from `data/sot/` (copied by the RQ1 notebook) unless `--sot` points elsewhere.

```bash
SOT=../Ship_of_theseus_paraphrased_copus
pytest                                                                  # invariants and paper numbers (~15 s)
python experiments/rq3_fingerprints/rq3_full_extended.py               # rewrites results/rq3_fingerprints (~2 min)
python experiments/rq2_attribution/rq2_attribution.py --sot $SOT       # RQ2 on the 200-document XSum set (~3 min)
python experiments/rq3_fingerprints/rq3_fingerprint.py --sot $SOT      # RQ3 on the XSum set (~8 min)
python experiments/rq2_attribution/rq2_full.py --limit 15 --sot $SOT   # smoke run of the full-corpus RQ2 runner
```

- **RQ1:** run `sot_analysis.ipynb` §1-§2 (writes the sample and floors), then `score_lexical.py`, `style_features.py`
  and `score_extra.py lexical` locally and `score_semantic.py`, `info_features.py` and `score_neural_extra.py` on a
  GPU (`colab_*.ipynb`), then the rest of the notebook.
- **RQ2 and RQ3, full corpus:** `rq2_full.py` (about 2 h) and `rq3_full.py` (about 1 h) run on Colab through their
  `colab_*.ipynb` runners; the notebooks then read the cached predictions. RQ3's predictions are committed.
- **Part II:** see `experiments/round_trip_translation/README.md`. Generation needs a GPU (vLLM). The 1.9 GB of inputs
  and caches are on the team's Google Drive, not in the repository, so Part II cannot be rerun from here alone; its
  committed results are the record.

## Data and reproducibility

Seeds, folds, model settings and feature definitions are those of the published runs. `pyproject.toml` pins the
libraries that change the classifier and lexical results; the figures were reproduced with matplotlib 3.11.2. Checked
for this layout:

- the RQ3 extended analysis reproduces every committed table and figure byte for byte from the committed predictions;
- the RQ2 cohort and texts rebuild identically from the corpus, and the length-only RQ2 scores match to 1e-16;
- RQ1 BLEU, ROUGE-L and content-word retention at T3 match `results/rq1_decay/decay_curves.csv`.

The GPU semantic scores, the full RQ2 cross-validation and the Part II pipeline were not rerun. The RQ2 and RQ3
full-corpus predictions were made on Colab and a GCP VM whose library versions were not recorded.

`data/derived/rq2_full_texts.parquet`, the MADLAD chain CSV and the round-trip example CSVs contain corpus text, and the
corpus has no licence file (`data/README.md`). NLLB-200 and COMETKiwi are licensed CC-BY-NC 4.0; Gemma requires
accepting Google's terms.

## Paper and presentation

`report/submission/` (7 pages) and `report/extended/` (23 pages) each hold `main.pdf` and the LaTeX source. Build
with XeLaTeX (`latexmk -xelatex main.tex`); the extended report needs a Devanagari font. The deck is in
`presentation/`: `npm ci && npm run build` (see `presentation/README.md`).

| Paper | Result files |
|---|---|
| RQ1 table and decay figure | `results/rq1_decay/decay_curves.csv`, `style_blocks_T3.csv`, `style_vs_content.csv` |
| RQ2 table | `results/rq2_attribution/full_scores.csv`, `full_rewriter_takeover.csv`, `full_retained_by_dataset.csv` |
| RQ3 tables and figures | `results/rq3_fingerprints/full_scores_main.csv` and `full_ext_*` (length, permutation, fingerprints) |
| Part II tables | `results/round_trip_translation/theseus_summary.json`, `report_extras.json`, `p2_ci.json` |

The PDF figures in `report/` were drawn from these files outside the repository's scripts.

## Contributors and references

- Shushruth Vijay Kallutla: Part II, the round-trip translation study.
- Samer Ahmed: the attribution and fingerprint protocol used by RQ2 and RQ3, the extended RQ3 analyses, the
  translation pilot.
- Sam Wong: the Part I analysis on the full corpus, the metric standard and the shared library.

Tripto, N. I., et al. 2024. *A Ship of Theseus: Curious Cases of Paraphrasing in LLM-Generated Texts.* ACL 2024,
6608-6625.
Corpus: <https://github.com/tripto03/Ship_of_theseus_paraphrased_copus>.
