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
| `rq2_full_texts.parquet` | `rq2_attribution/rq2_full.py texts` | 216,866 texts: every original and T1-T3 paraphrase of the cohort, with ids and labels (zstd) |
| `rq2_full_texts_meta.parquet` | `rq2_attribution/rq2_full.py texts` | The same rows without text |
| `rq2_full_features.parts/full_text_*.parquet` | `rq2_attribution/rq2_full.py features` | 187 stylometric features per text, full-text variant |
| `rq3_full_predictions.parquet` | `rq3_fingerprints/rq3_full.py` (GCP VM, 2026-12-02) | All 3,002,760 out-of-fold paraphraser predictions |
| `rq3_full_pool_features.parquet` | `rq3_fingerprints/rq3_full.py` | Text-free descriptives per text (lengths, punctuation, MATTR, typography) |
| `samer_*` | Samer's pipeline (branch `feature/sam-experiments`, commit `3ce4337`) | His 200-document XSum manifest, reference lists, T0 features, folds and RQ2 predictions, used by the RQ2/RQ3 port checks |

Script paths are relative to `experiments/`. `sot_sample.parquet` and `sot_style_vocab.json` were regenerated from the
corpus and checked against the committed RQ2 texts and features.

## Local only

Everything else under `data/` is ignored by git:

- `data/sot/`: the corpus copy.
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

These tracked files contain corpus text, all committed before the 2026-12 reorganization:

| File | Corpus text |
|---|---|
| `data/derived/rq2_full_texts.parquet` | 216,866 full texts: originals and T1-T3 paraphrases, all 7 datasets |
| `results/round_trip_translation/examples/name_swap_candidates.csv`, `name_addition_candidates.csv` | XSum sentences with their round-trip versions |
| `results/translation_pilot/madlad_round1/chain_es_madlad4003b.csv` | 200 full XSum originals with translations |
| `experiments/translation_pilot/01_RQ1_Translation_Decay.ipynb` | Excerpts in stored outputs |
| `presentation/data/{examples,rq2_example,fingerprint_example,fingerprint_candidates}.json`, `presentation/manim/data/anim_data.json`, `presentation/PRESENTATION_WALKTHROUGH.md` | Short excerpts and examples shown in the deck |

The other committed caches hold ids, labels, features and predictions only.
