# MADLAD-400 round trip, round 1

`madlad_explorer.ipynb` translates 200 XSum originals (deterministic, source-balanced selection) English → Spanish
→ English with `google/madlad400-3b-mt` and scores the result. It produced the first round of the MADLAD chain in the
translation pilot (`../README.md`).

- Translation: sentence-packed chunks of at most 300 tokens, batch size 4, greedy decoding (`num_beams=1`).
- Hardware: one V100 (32 GB) on Northeastern's Explorer cluster. The notebook builds its own Python environment and
  uses Explorer paths (`~/degree_zero_madlad_v100`, `/scratch/$USER`); adapt them to run elsewhere.
- Outputs in `results/translation_pilot/madlad_round1/`:
  - `chain_es_madlad4003b.csv`: originals, Spanish translations, back-translations and validation flags
    (197 valid, 3 flagged); it contains corpus text and is kept locally, not distributed;
  - `matched_item_metrics.csv`: per-document lexical and stylistic metrics for the 197 valid outputs.

Median scores over the 197 valid documents: BLEU 0.604, ROUGE-L 0.831, chrF 0.793, word retention 0.836,
function-word cosine 0.972, punctuation F1 0.853. The E5 (0.982) and BERTScore F1 (0.922) medians came from a
separate evaluation step that is not in this notebook. These are preservation scores (higher = closer to T0) and are
not on the same scale as the Qwen pilot's normalized change scores.
