# Round-trip translation as a Ship of Theseus (Shushruth Vijay Kallutla)

Part II of the research paper. XSum texts from the Ship of Theseus corpus (Tripto et al., 2024;
3,047 texts, 7 authors) are round-tripped through four translators (Qwen3-4B, Gemma3-4B, Phi4-mini, NLLB-600M)
and two pivots (Spanish, Chinese). Tripto et al.'s analyses are repeated on the round trips (attribution, style
and content deviation, detection, author shift), and each round trip is checked for contradiction against the
original with NLI.

## Layout

| Path | What |
|---|---|
| `notebooks/degree_zero_generate.ipynb` | **Generation only.** Fills the 4 × 2 grid of round trips (vLLM for the LLMs, Hugging Face for NLLB; Colab GPU, one LLM per session) and checks the outputs. Writes only `grid_generations.jsonl`. |
| `notebooks/degree_zero_theseus.ipynb` | **All analysis.** Reads `grid_generations.jsonl`, flags the outputs and builds `grid_T1.csv`, then P1–P8 (Tripto et al.'s analyses), A–F (translator vs pivot), G–Z and I (truth: contradiction, names, legs, agreement across round trips). Writes every cache, `theseus_summary.json` and the figures. |
| `scripts/p2_ci_cell.py` | P2 attribution intervals from `p2_preds.pkl` without the notebook (same as notebook cells P2, P2b). |
| `scripts/report_extras.py` | Added / contradicted / omitted per round trip and two-judge agreement (same as cells G6 and I). Stdlib only, ~5 s. |
| `scripts/extract_name_examples.py` | Candidate sentences with a name absent from the original (same as cell I3). |
| `qwen_spanish_pilot/` | The earlier Qwen–Spanish run whose chain is the grid's Qwen · es cell (its own README). |
| `results/round_trip_translation/theseus_summary.json` | Every number the analyses produce. |
| `results/round_trip_translation/{p2_ci,report_extras}.json` | Outputs of the two scripts. |
| `results/round_trip_translation/figures/` | Figures used in the report. |
| `results/round_trip_translation/examples/` | Hand-picked examples (`curated_examples.md`). The candidate lists they were picked from contain corpus text and are kept locally, not distributed (`extract_name_examples.py` rewrites them). |
| `data/round_trip_translation/` | Inputs and caches, **not committed** (see below). |

## Running

The notebooks run on Colab with `IN_DIR = OUT_DIR = "/content/drive/MyDrive/degree_zero"`, in this order:

1. `degree_zero_generate.ipynb`: set `GENERATE` to the cells for each session and rerun until every cell is
   done (already done: the store is complete, `GENERATE = []`).
2. `degree_zero_theseus.ipynb`: GPU parts are switched on in the config cell (`FINETUNE_BERT`, `RUN_LEGS`);
   everything else reuses the caches.

Each file in `OUT_DIR` has one writer: the generate notebook writes the store, the analysis notebook everything
else. The earlier combined notebook (`degree_zero_model_vs_language.ipynb`) is retired; every analysis it had is
in `degree_zero_theseus.ipynb`, newer.

The scripts run locally from any directory and read `data/round_trip_translation/`:

```bash
python3 experiments/round_trip_translation/scripts/report_extras.py
python3 experiments/round_trip_translation/scripts/extract_name_examples.py
python3 experiments/round_trip_translation/scripts/p2_ci_cell.py   # needs numpy, pandas, scikit-learn; ~4 min
```

## Data (`data/round_trip_translation/`, not in git)

1.9 GB, kept on Drive (`degree_zero/`). The scripts need `grid_T1.csv`, `grid_nli_norm.csv`,
`grid_nli_norm_contradicted.csv`, `grid_legs_norm_nli_600.csv` and `p2_preds.pkl`. The rest are notebook inputs
and caches: `chain_es_Qwen3-4B-Instruct-2507.csv` (the Qwen · es pilot), `grid_generations.jsonl` (every
generated pivot text and round trip), `grid_metrics*.csv`, `grid_nli_vs_human_norm.csv` and the embedding caches
(`*.npz`).

## Notes

- Unlike the rest of the repo, this part compares the two pathways on purpose: it follows Tripto et al.'s design,
  and the corpus' paraphrases (ChatGPT ×1 etc.) of the same texts are its reference rewriters (agreed with the team).

- The Ship of Theseus corpus is Tripto et al.'s; it is downloaded by the notebook, not stored here (the candidate
  CSVs, which quote original and round-trip sentences, are not distributed).
- Shushruth's original commit is `dbcae44` (pull request #2); main received it in squash commit `3ff9977`.
- The NLI verdicts come from one English judge (DeBERTa-v3-large); a multilingual judge agrees on rates and
  rankings but only partly on individual sentences (`I2_judge_agreement`).
