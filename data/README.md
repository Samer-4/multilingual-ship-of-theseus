# Data

## The corpus

All experiments read the Ship of Theseus paraphrased corpus of Tripto et al. Clone it next to this repository, at the
commit the results were produced from (the upstream head since 2023-12-13):

```bash
git clone https://github.com/tripto03/Ship_of_theseus_paraphrased_copus ../Ship_of_theseus_paraphrased_copus
git -C ../Ship_of_theseus_paraphrased_copus checkout 4423d8c29ab3d13170e8a396cec2afda723823f9
```

`config.yaml` points `corpus_src` there. The RQ1 notebook copies the CSVs into `data/sot/`, the default `--sot` of
the scripts; pass `--sot ../Ship_of_theseus_paraphrased_copus` to read the clone directly.

## Committed caches (`data/derived/`)

The RQ3 tables rebuild from these files without the cloud run. RQ2 on the full corpus still needs
`rq2_full_predictions.parquet` (not committed) or a Colab rerun of `rq2_full.py`, since only the full-text features
are here.

| File | Made by | Content |
|---|---|---|
| `sot_sample.parquet` | `completer_originals()` (`rq1_decay/sot_analysis.ipynb` §2) | The 16,682 completer originals (dataset, source, key) |
| `sot_style_vocab.json` | `rq1_decay/style_features.py` | Function-word and most-frequent-word lists fitted on 300 reference texts per dataset |
| `rq2_full_texts_meta.parquet` | `rq2_attribution/rq2_full.py texts` | Ids, labels, opening words and word counts of the 216,866 RQ2 texts (no text) |
| `rq2_full_features.parts/full_text_*.parquet` | `rq2_attribution/rq2_full.py features` | 187 stylometric features per text, full-text variant |
| `rq3_full_predictions.parquet` | `rq3_fingerprints/rq3_full.py` (GCP VM, 2026-12-02) | All 3,002,760 out-of-fold paraphraser predictions |
| `rq3_full_pool_features.parquet` | `rq3_fingerprints/rq3_full.py` | Text-free descriptives per text (lengths, punctuation, MATTR, typography) |
| `samer_*` | Samer's pipeline (branch `feature/sam-experiments`, commit `3ce4337`) | His 200-document XSum manifest, reference lists, T0 features, folds and RQ2 predictions, used by the RQ2/RQ3 port checks |

Script paths are relative to `experiments/`. `sot_sample.parquet` and `sot_style_vocab.json` were regenerated from the
corpus and checked against the RQ2 texts and features.

## Rebuilding the full texts

`rq2_full_texts.parquet` (216,866 texts: every original and T1-T3 paraphrase of the cohort) contains corpus text
and is not distributed. Rebuild it from the pinned clone (about 20 s). Its rows, columns and values are identical
to the file the reported runs used; only the parquet encoding differs. The step also rewrites the tracked
`rq2_full_texts_meta.parquet` with the same content, so restore that file afterwards:

```bash
python experiments/rq2_attribution/rq2_full.py texts --sot ../Ship_of_theseus_paraphrased_copus
git checkout -- data/derived/rq2_full_texts_meta.parquet
```

It is needed by the later `rq2_full.py` stages, `rq3_full.py`, `rq1_decay/pos_tags.py`, the presentation scripts
that quote texts and one test (skipped without it). The RQ3 extended analysis does not need it.

## Local only

Everything else under `data/` is ignored by git:

- `data/sot/`: the corpus copy.
- `data/derived/rq2_full_texts.parquet`: the RQ2 full texts (see above).
- `data/derived/`: RQ1 score caches (`sot_pairs_*`, `sot_floors_*`, `sot_style_features_v2.parquet`; the semantic and
  information scores come from the Colab runners), the RQ2 predictions (`rq2_full_predictions.parquet`) and smoke
  runs (`*_limitN`).
- `data/round_trip_translation/`: inputs and caches of the round-trip study (1.9 GB, kept on Google Drive).
- `data/translation_pilot/`: the translation pilot's text tables, needed only by two presentation data scripts.

## Licensing

The upstream corpus repository has no licence file and its README states no terms of use (GitHub reports no licence).
Its texts come from CMV, ELI5, SciGen, TL;DR, WritingPrompts, XSum and Yelp, plus generations by six LLM families,
and the original sources carry their own terms. This repository's own licence, which has not been chosen, would cover
the code and our derived results, not the corpus texts.

These files contain bulk corpus text. They are kept locally but no longer tracked (they remain in earlier commits):

| File | Corpus text | To recreate |
|---|---|---|
| `data/derived/rq2_full_texts.parquet` | 216,866 full texts: originals and T1-T3 paraphrases, all 7 datasets | `rq2_full.py texts` (above) |
| `results/round_trip_translation/examples/name_swap_candidates.csv`, `name_addition_candidates.csv` | XSum sentences with their round-trip versions | `extract_name_examples.py`, from the Drive inputs |
| `results/translation_pilot/madlad_round1/chain_es_madlad4003b.csv` | 200 full XSum originals with translations | A GPU rerun of `madlad_explorer.ipynb` |

These tracked files still contain short corpus excerpts:

| File | Corpus text |
|---|---|
| `results/round_trip_translation/examples/curated_examples.md` | A few words around each hand-picked name change |
| `experiments/translation_pilot/01_RQ1_Translation_Decay.ipynb` | Excerpts in stored outputs |
| `presentation/data/{examples,rq2_example,fingerprint_example,fingerprint_candidates}.json`, `presentation/manim/data/anim_data.json`, `presentation/PRESENTATION_WALKTHROUGH.md` | Short excerpts and examples shown in the deck |

The other committed caches hold ids, labels, features and predictions only.
