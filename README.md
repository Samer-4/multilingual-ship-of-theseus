# Multilingual Ship of Theseus

A research project for Northeastern University's CS 6120: Natural Language Processing.

## Overview

This project investigates how repeated rewriting affects the lexical, semantic, and stylistic characteristics of text.

Building on the Ship of Theseus paraphrasing study by Tripto et al., we study two rewriting pathways **as separate analyses**:

1. **English-only paraphrasing:** Original English text undergoes three successive paraphrasing iterations (T0 through T3).
2. **Multilingual round-trip translation:** Original English text is translated into Spanish and back into English, over up to three round trips.

Each pathway is analysed on its own terms (decay of meaning and style, source attribution, rewriter fingerprint). Following our instructor's advice, the two pathways are analysed and reported separately rather than compared head to head.

All three research questions are asked of each pathway:
- **RQ1:** how do lexical, semantic, stylistic and information preservation decay over rounds?
- **RQ2:** can the original source of a text still be identified after rewriting?
- **RQ3:** can the rewriting model itself be identified from its output?

## Part A: Paraphrasing analysis (`Sam/`)

The paraphrasing analysis covers the existing Ship of Theseus corpus across seven datasets and four paraphrasing models: ChatGPT, PaLM, Pegasus, and Dipper.

It measures:
- Lexical preservation: BLEU, ROUGE-L, word retention
- Semantic preservation: BERTScore, sentence embedding similarity
- Stylistic preservation: punctuation, function words, syntax/POS, surface features, and character n-grams

Files (all under `Sam/`):
- RQ1: `Sam/notebooks/sot_analysis.ipynb` -> `Sam/results/sot_analysis/`
- RQ2: `Sam/notebooks/rq2_source_attribution.ipynb` -> `Sam/results/rq2_attribution/` (protocol: `Sam/docs/protocol_rq2.md`)
- RQ3: `Sam/notebooks/rq3_rewriter_fingerprint.ipynb` -> `Sam/results/rq3_fingerprint/` (protocol: `Sam/docs/protocol_rq3.md`)
- Code: `Sam/scripts/` and `Sam/src/pilot/`
- Metric definitions: `Sam/docs/metric_standard.md`

## Part B: Round-trip translation analysis (`Samer/`, `experiments/`)

### Three-translator study (`Samer/`)

MADLAD-400-3B, NLLB-200-1.3B and Qwen3-4B, each run through three English -> Spanish -> English round trips on 200 XSum T0 documents (matched cohort: 193). RQ1-RQ3 notebooks, figures and aggregate tables are in `Samer/`; the findings are in `Samer/SUMMARY.md`.


### Qwen round-trip pilot

This experiment uses `Qwen/Qwen3-4B-Instruct-2507`, a general-purpose instruction-tuned language model, to investigate how English-Spanish-English round-trip translation affects textual preservation.

- Dataset: XSum subset of the Ship of Theseus corpus
- Documents evaluated: 3,208 valid texts
- Pipeline: English (T0) -> Spanish -> English (T1)
- Translation strategies: Literal and free translation

The experiment evaluates changes across lexical, semantic, and stylistic dimensions, including multilingual E5 content distance, chrF loss, bigram loss, Burrows' Delta, cosine-based stylistic distance, function-word distance, and sentence-length changes.

Selected median normalized changes from the original text (lower indicates less change):

| Metric | Qwen Free Round-Trip |
|---|---:|
| Content distance (E5) | 0.295 |
| chrF loss | 0.377 |
| Bigram loss | 0.484 |
| Burrows' Delta | 0.319 |
| Style cosine distance | 0.260 |
| Function-word distance | 0.191 |
| Sentence-length change | 0.207 |

These are normalized *change* scores and should not be directly compared with MADLAD's preservation scores. (The pilot's metrics notebook also computes a ChatGPT T1 reference; following the decision to analyse the two pathways separately, it is not reported here.)

Qwen experiment files:

- `experiments/qwen_translation/` - Translation, pilot, evaluation, and quality-estimation notebooks
- `results/qwen_translation/metrics_items.csv` - Item-level evaluation metrics
- `results/qwen_translation/metrics_summary.json` - Aggregated results

The original Qwen translation-chain CSV outputs are not yet included in the repository.


### MADLAD-400 round-trip pilot

This pilot uses Google's `google/madlad400-3b-mt` specialized translation model.

- Dataset: Source-balanced XSum subset
- Documents attempted: 200
- Valid outputs: 197
- Pipeline: English -> Spanish -> English
- Hardware: NVIDIA Tesla V100, 32 GB

Selected median results:

| Metric | Score |
|---|---:|
| Multilingual E5 cosine | 0.9818 |
| BERTScore F1 | 0.9217 |
| BLEU | 0.604 |
| ROUGE-L | 0.831 |
| chrF | 0.793 |
| Word retention | 0.836 |
| Function-word cosine | 0.972 |
| Punctuation F1 | 0.853 |

The E5 and BERTScore evaluations were conducted separately from the main MADLAD translation notebook. Their summary values are reported here, but their evaluation code and document-level outputs are not yet included in the repository.

MADLAD experiment files:
- `experiments/madlad_translation/`
- `results/madlad_translation/`

## Future Work

- Expand round-trip translation to the remaining Ship of Theseus dataset domains.
- Evaluate four translation models: two general-purpose LLMs and two specialized translation models.
- Investigate additional intermediate languages.

## Dataset and References

Original corpus: [Ship of Theseus Paraphrased Corpus](https://github.com/tripto03/Ship_of_theseus_paraphrased_copus)

Back-translation: [Sennrich et al. (2016)](https://aclanthology.org/P16-1009/)

## Project Status

Active research project. 
