# Qwen3-4B, English → Spanish → English

The earlier single-translator run of the round-trip study. `degree_zero_chain.ipynb` wrote
`chain_es_Qwen3-4B-Instruct-2507.csv`, which `../notebooks/degree_zero_generate.ipynb` imports as the Qwen–Spanish
cell of the 4 × 2 grid (same prompts and greedy decoding; the token cap was 2× the input length here and 3× in the
grid notebook).

| Notebook | What it does |
|---|---|
| `degree_zero_spanish_pilot.ipynb` | First prompt tests on a small sample: literal, free, reworded-free and adaptation prompts against a word-for-word gloss |
| `degree_zero_chain.ipynb` | One round trip (T0 → S1 → T1) with vLLM for every original of the chosen domains; generation only |
| `degree_zero_metrics.ipynb` | Round-trip metrics (e5 content, chrF, Burrows' Delta, function words, entities, numbers), raw and normalized by unrelated-text distances |
| `degree_zero_qe.ipynb` | Reference-free quality estimation with COMETKiwi, in its own environment |

All four run on Colab with `/content/drive/MyDrive/degree_zero` as the data folder. The chain CSV is not in the
repository. `results/round_trip_translation/qwen_spanish_pilot/` holds the metrics notebook's outputs
(`metrics_items.csv`, `metrics_summary.json`; 3,208 valid XSum documents). Its scores are normalized *change*
(lower = more preserved), unlike the MADLAD pilot's preservation scores.
