# RQ2 / RQ3 full-corpus data (paraphrase pathway)

Derived data from the all-7-datasets runs, committed so the RQ2 and RQ3 analyses can be redone without rerunning the
Colab / cloud jobs. To use them, copy them into `Sam/data/derived/` (the scripts and notebooks read from there).

| File | Made by | Content |
|---|---|---|
| `rq2_full_texts.parquet` | `Sam/scripts/rq2_full.py` (Colab) | 216,866 texts: every original (T0) and paraphrase (T1-T3) of the 16,682 completer originals, with ids, source, paraphraser, round. Re-saved with zstd compression (identical content) to stay under GitHub's 100 MB limit |
| `rq2_full_texts_meta.parquet` | `Sam/scripts/rq2_full.py` (Colab) | Text metadata without the text |
| `rq2_full_features.parts/full_text_*.parquet` | `Sam/scripts/rq2_full.py` (Colab) | 187 stylometric features per text (full-text variant, 11 chunks) |
| `rq3_full_predictions.parquet` | `Sam/scripts/rq3_full.py` (GCP VM, 2026-12-02) | All 3,002,760 out-of-fold paraphraser predictions, 189 jobs, no text |
| `rq3_full_pool_features.parquet` | `Sam/scripts/rq3_full.py` | Text-free descriptives per text (lengths, punctuation, MATTR, typography) |

Texts come from the Ship of Theseus paraphrased corpus (Tripto et al.):
https://github.com/tripto03/Ship_of_theseus_paraphrased_copus
