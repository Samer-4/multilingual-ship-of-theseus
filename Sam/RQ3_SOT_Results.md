# RQ3: Do paraphrasers leave their own fingerprint?

1. **Question.** RQ2 asks whether the *original source* survives paraphrasing. RQ3 asks the reverse: given a paraphrase (T1, T2 or T3) of a text the classifier has never seen, can it tell **which paraphraser** wrote it (ChatGPT, PaLM, Dipper or Pegasus)?
2. **Short answer.**
   - **Yes, strongly.** Character n-grams identify the paraphraser at **0.83** chance-corrected macro-F1 (0 = chance, 1 = perfect), pooled over rounds and all 7 datasets.
   - **The fingerprint grows every round:** 0.79 at T1, 0.84 at T2, 0.87 at T3.
   - **It is not just length** (length alone: 0.37) **and not typography** (normalising curly quotes and dashes costs 0.01).
   - **It holds in every dataset** (0.79-0.87) and transfers across rounds and to unseen sources.
   - **PaLM is the least distinctive** (F1 0.80); ChatGPT, Pegasus and Dipper are recognised almost every time (0.88-0.91).

Source: `notebooks/rq3_rewriter_fingerprint.ipynb` (§5-6 full corpus; §1-4 the XSum replication). Protocol: `docs/protocol_rq3.md`. Tables and figures: `results/rq3_fingerprint/`.

---

## Method

| | |
|---|---|
| Protocol | Samer Ahmed's paraphraser-identification protocol, same classifiers as RQ2 (`src/pilot/attribution.py`) |
| Classes | 4 paraphrasers, chance = 0.25 macro-F1 |
| Training | All paraphrases (T1-T3) of the training articles, with the paraphraser as the label |
| Splits | 5 article-grouped folds × 1 shuffling: an article's texts are always on one side, so the classifier cannot recognise content |
| Models | TF-IDF character 2-5-grams (headline), TF-IDF word 1-2-grams, 187 stylometric features, stylometric without sentence features, and a length-only control. All logistic regression with fixed hyperparameters |
| Experiments | Main; cross-round (train on one round, test on another); leave one original source out of training; typography controls |
| Uncertainty | 95% article-cluster bootstrap CIs (pooled CIs within ±0.006) |

**Chance-corrected macro-F1** = (macro-F1 − 0.25) / 0.75: 0 = chance, 1 = perfect.

Two scopes:

- **Full corpus (headline):** 16,682 originals, 2,996 articles, 7 datasets, 200,184 paraphrase texts. Each dataset has its own classifiers; predictions are pooled. 189 cross-validation jobs, 3.0M predictions; run with `scripts/rq3_full.py` on a 32-core GCP VM (2026-12-02).
- **XSum replication:** Samer's 184 XSum documents (31 articles), 5 folds × 5 shufflings. Reproduces his protocol; too small for the headline (CIs about ±0.04).

---

## 1. Main result: the paraphraser is easy to identify (all 7 datasets)

Chance-corrected macro-F1 [95% CI]:

| Features | T1 | T2 | T3 | T1-T3 |
|---|---|---|---|---|
| Character n-grams | 0.79 [0.78, 0.79] | 0.84 [0.84, 0.85] | 0.87 [0.86, 0.87] | **0.83** [0.83, 0.84] |
| Word n-grams | 0.74 [0.74, 0.75] | 0.81 [0.81, 0.82] | 0.84 [0.83, 0.84] | 0.80 [0.79, 0.80] |
| Stylometric | 0.70 [0.69, 0.70] | 0.75 [0.75, 0.76] | 0.78 [0.78, 0.79] | 0.74 [0.74, 0.75] |
| Stylometric, no sentence features | 0.68 [0.68, 0.69] | 0.74 [0.74, 0.75] | 0.77 [0.77, 0.77] | 0.73 [0.73, 0.74] |
| Length only | 0.31 [0.31, 0.32] | 0.37 [0.37, 0.38] | 0.41 [0.41, 0.42] | 0.37 [0.36, 0.37] |

- **Every model improves from T1 to T3.** Each round pushes the text further toward the paraphraser's own style.
- **Length explains little.** The text models are 0.37-0.46 above the length-only control, so the fingerprint is mostly in word and character choices.
- **Sentence segmentation is not needed.** Dropping sentence-boundary features costs 0.01.

![Identifiability by dataset](results/rq3_fingerprint/full_identifiability_by_dataset.png)

## 2. The same in every dataset

Pooled T1-T3, chance-corrected:

| Dataset | Char n-grams | Word n-grams | Stylometric | Length only |
|---|---|---|---|---|
| CMV | 0.86 | 0.82 | 0.78 | 0.38 |
| ELI5 | 0.81 | 0.78 | 0.74 | 0.34 |
| SciGen | 0.84 | 0.84 | 0.71 | 0.41 |
| TL;DR | 0.79 | 0.76 | 0.72 | 0.37 |
| WritingPrompts | 0.83 | 0.77 | 0.75 | 0.31 |
| XSum | 0.83 | 0.76 | 0.74 | 0.38 |
| Yelp | 0.87 | 0.86 | 0.76 | 0.38 |
| **All** | **0.83** | **0.80** | **0.74** | **0.37** |

## 3. Per paraphraser

Per-class F1, pooled T1-T3:

| Paraphraser | Char n-grams | Word n-grams | Stylometric | Length only |
|---|---|---|---|---|
| ChatGPT | 0.91 | 0.91 | 0.83 | 0.66 |
| Pegasus | 0.90 | 0.87 | 0.88 | 0.57 |
| Dipper | 0.88 | 0.85 | 0.83 | 0.54 |
| PaLM | 0.80 | 0.77 | 0.69 | 0.34 |

- **PaLM is the least distinctive.** The char model labels 11% of PaLM's texts as Dipper and 9% as ChatGPT; the stylometric model labels 15% as ChatGPT.
- **What each paraphraser does** (all datasets, T3; length relative to the same document's T0):

| Paraphraser | Words vs T0 | Mean sentence length | Comma rate | Vocabulary diversity (MATTR) | Texts with curly quotes / long dashes |
|---|---|---|---|---|---|
| ChatGPT | 86% | 18.8 | 0.053 | 0.83 | 0.5% |
| PaLM | 84% | 18.4 | 0.044 | 0.80 | 12% |
| Dipper | 77% | 18.9 | 0.052 | 0.76 | 49% |
| Pegasus | 68% | 13.3 | 0.020 | 0.77 | 0% |

Pegasus shortens most and writes the shortest sentences with the fewest commas. Dipper lowers vocabulary diversity and adds curly quotes or long dashes to about half its texts. ChatGPT keeps the richest vocabulary.

## 4. Robustness

- **Across rounds.** A model trained on one round still works on another (chance-corrected):

| Char n-grams, trained on ↓ / tested on → | T1 | T2 | T3 |
|---|---|---|---|
| T1 | 0.79 | 0.82 | 0.85 |
| T2 | 0.77 | 0.84 | 0.86 |
| T3 | 0.76 | 0.83 | 0.87 |

  T3 is the easiest round whichever round the model was trained on (stylometric: 0.75-0.78 on T3).
- **Unseen sources.** With one original source held out of training, char n-grams stay at 0.70-0.86 and stylometric at 0.64-0.77. Held-out OpenAI texts are the hardest (0.70 / 0.64).
- **Typography.** Normalising curly quotes and dashes costs 0.013 (char 0.831 → 0.818); dropping the typography rates costs 0.014 (stylometric 0.742 → 0.728). Dipper's typography is not what makes it recognisable.

## 5. The small XSum set gives a different ranking

On Samer's 184 XSum documents (31 articles), stylometric features led (0.60 [0.56, 0.64] vs 0.55 [0.50, 0.60] for char n-grams) and length alone reached 0.39. On the full XSum dataset (476 articles), char n-grams reach 0.83 and stylometric 0.74. Same domain and protocol, so the difference is training size: the TF-IDF models (about 200k features) need many examples, while the 187 stylometric features saturate early. The full-corpus numbers are the headline.

---

## Link to RQ2

Paraphrasers erase the source's signal (RQ2) and stamp their own (RQ3), and both effects grow over rounds. ChatGPT is the extreme on both counts: it keeps 21% of the source signal and is the most recognisable (F1 0.91). The two are not one effect seen twice: Pegasus keeps the most source signal (56%) yet is almost as recognisable (0.90), while PaLM keeps less (41%) and is the least recognisable (0.80).

## Caveats

- **One fold split** (5 folds × 1 shuffling, protocol §8). With about 2,400 articles per dataset one split is stable, and the CIs come from the article bootstrap.
- **Pegasus repetition loops.** 3.9% (T1) to 6.3% (T3) of Pegasus texts contain a repetition loop (often a repeated phone number). They are still in the cohort and may make Pegasus slightly easier to recognise. A rerun without them is pending.
- **Mixed paraphrasers.** Dipper and Pegasus are dedicated paraphrase models; ChatGPT and PaLM are general LLMs.
- **Classifier, not cause.** Feature-level patterns describe what the classifier uses, not why the paraphrasers behave as they do.

## Files

| File | Content |
|---|---|
| `results/rq3_fingerprint/full_scores_main.csv` | Full corpus: every dataset (and "all") × model × round (and T1-T3), raw and chance-corrected macro-F1 with CIs |
| `results/rq3_fingerprint/full_identifiability_by_dataset.{csv,png}` | Section 2 |
| `results/rq3_fingerprint/full_per_class.csv`, `full_descriptives.csv` | Section 3 |
| `results/rq3_fingerprint/full_scores_cross_round.csv`, `full_cross_round.png`, `full_scores_leave_one_source_out.csv`, `full_typography_controls.csv` | Section 4 |
| `results/rq3_fingerprint/scores_main.csv`, `per_class.csv`, `scores_cross_round.csv`, `scores_leave_one_source_out.csv`, `typography_controls.csv`, `*.png` (no `full_` prefix) | XSum replication (section 5) |
| `data/derived/rq3_full_predictions.parquet` (not committed) | All 3.0M full-corpus predictions, no text |
