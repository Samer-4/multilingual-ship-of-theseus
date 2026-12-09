# Archived walkthrough sections (supplementary and appendix slides)

Verbatim from PRESENTATION_WALKTHROUGH.md before the slides were archived on 2026-12-08; slide numbers are those of the two-part deck (15–30).

## Appendix: method slides

Moved out of the main talk (every group shares this setup). Same content as before; no time budget.

### A1 (slide 15) · BLEU counts shared words; BERTScore matches meaning

- **Section:** RQ1 · **Clicks:** 4
- **Initially visible:** two halves. Left, "WORDING · BLEU": T0 *"the old ship sailed across the dark sea"* and T1 *"the old ship sailed over the sea"* as boxed tokens. Right, "MEANING · BERTSCORE": T0 *"The old ship crossed the stormy sea."* and T1 *"An ancient vessel sailed across rough waters."* as plain text.

| Click | What happens |
|---|---|
| 1 | Shared words get gold frames in both BLEU sentences; the rows "shared phrases of 1–4 words" fill: **6/7, 3/6, 2/5, 1/4**. |
| 2 | **BLEU 0.39** appears: "Many shared words, few shared long phrases." (1 = identical wording · checked against sacrebleu ✓). |
| 3 | Left half dims. Right: the 8 × 9 word-by-word similarity matrix fills in (gold = more similar); "vessel ≈ ship 0.95" is ringed. |
| 4 | Each candidate word's best match gets a white ring ("each word keeps its best match"); **BERTScore 0.64** appears: "No word in common, yet close in meaning." (bert_score F1 0.94, rescaled with its baseline). Left half returns to full brightness. |

- **Intuition:** BLEU rewards the same words, BERTScore the same meaning.
- **Caveats:** sentence-level toy pairs; the research scores whole documents and reports both on the retained scale (slide 4 note). The BLEU formula (brevity penalty × geometric mean) and the BERTScore P/R/F1 details are in the speaker notes.
- **Transition:** "Wording and meaning are two things a rewrite can keep. The third is style."

### A2 (slide 16) · Style is how something is written

- **Section:** RQ1 · **Clicks:** 3
- **Initially visible:** the toy sentence *"However, the old ship still sails the same sea."* as boxed tokens.

| Click | What happens |
|---|---|
| 1 | POS tags appear under each token; punctuation framed blue, function words gold, "sails" ivory with its character 3-grams; a key, and "+ sentence and word length · measured on every whole text, then T0 is compared with each rewrite". |
| 2 | "CHATGPT · T3": five family bars on a 0 (like an unrelated text) to 1 (same as T0) scale: surface **0.40**, punctuation **0.33**, function words **0.45**, syntax **0.56**, character **0.54**. |
| 3 | Punctuation is marked "most fragile"; a dashed "mean" line; **STYLE 0.45**: "the mean of the five families: ChatGPT keeps under half of the original style." |

- **Caveats:** the 11 underlying comparison measures are in the speaker notes; everything fitted uses held-out reference texts.
- **Transition:** "So what survives three rounds?"

### A3 (slide 17) · Train on originals, test on unseen articles

- **Section:** RQ2 · **Clicks:** 4
- **Initially visible:** 15 article columns; T0 holds each article's 7 source versions, T1–T3 the 4 paraphrasers' rewrites.

| Click | What happens |
|---|---|
| 1 | Three articles move to a "held-out articles" zone. "Split by article: all texts of an article stay on one side." |
| 2 | Training originals framed gold, training rewrites dim. "Train on originals only: the classifier never sees a rewrite." |
| 3 | Held-out T0–T3 framed white. "Test on unseen articles: their originals and every paraphrase round. 5 folds × 5 repeats · a separate classifier for each dataset." |
| 4 | Right: the real 7 × 7 matrix "Originals: true source → predicted source" (row %, diagonal Human 65, BigScience 81, Eleuther-AI 84, LLAMA 53, OpenAI 89, PaLM 61, Tsinghua 55). "macro-F1 **0.70** on originals · chance 0.14 · macro-F1 averages the F1 of the 7 sources, so every source counts equally." |

- **Caveats:** the matrix pools 7 datasets × 5 repeats (83,410 predictions); char n-grams, shared opening removed. LLaMA, Tsinghua and Human are confused most.

## Appendix: extra findings

Moved out of the main talk; no time budget.

### E1 (slide 18) · How hard you paraphrase matters

- **Section:** RQ1 · **Clicks:** 2
- **Initially visible:** headings only.

| Click | What happens |
|---|---|
| 1 | Left "KEPT AT T3, BY PARAPHRASE STRENGTH": bars for wording / style / meaning: Pegasus slight 0.64 / 0.80 / 0.92, Pegasus full 0.26 / 0.47 / 0.80, Dipper low 0.32 / 0.64 / 0.88, Dipper default 0.07 / 0.36 / 0.68, Dipper high 0.00 / −0.23 / −0.11. "A light paraphrase keeps most of the text · Dipper's strongest setting ends no closer to the original than an unrelated text". |
| 2 | Right "WORDS CHANGED EACH ROUND": T0→T1, T1→T2, T2→T3 lines (ChatGPT 71 → 41 → 36%, PaLM 53 → 26 → 19%, Pegasus 53 → 39 → 33%, Dipper 88 → 86 → 83%). "Dipper never settles · It rewrites 83–88% of the words every round; the others slow down". |

- **Transition:** "ChatGPT keeps the meaning but rewrites in its own voice. Can we still tell who wrote the original?"

### E2 (slide 19) · The leftover source signal is mostly text length

- **Section:** RQ2 · **Clicks:** 3
- **Initially visible:** legend (full text · length only · cut to 50 words), axis, chance line, rows for originals and each paraphraser.

| Click | What happens |
|---|---|
| 1 | Full-text bars: originals 0.70, ChatGPT 0.26, PaLM 0.37, Dipper 0.30, Pegasus 0.46. |
| 2 | Dashed length-only bars: 0.42, 0.19, 0.26, 0.30, 0.35. "Length alone gets most of the way · For Dipper the text adds nothing: gain 0.00 at T3". |
| 3 | Faded "cut to 50 words" bars: 0.50, 0.16, 0.22, 0.19, 0.34. "Cut to 50 words, only Pegasus keeps a clear signal · ChatGPT, PaLM and Dipper fall to 0.16–0.22, near chance (0.14)". |

- **Caveats:** truncation doesn't remove length completely (short texts, sentence statistics), so cut originals still reach 0.50.

## Supplementary slides 20–22 (Q&A only, ≤ 1 click each)

| # | Title | Shows | Evidence |
|---|---|---|---|
| S1 | Every metric at T3 | all RQ1 metrics (lexical, semantic, style, information) on the retained scale per paraphraser | actual; information metrics are heuristic warnings |
| S2 | Retained attribution at T3, per dataset | heatmap of retained source attribution, dataset × paraphraser | actual |
| S3 | Where every number comes from | inputs with hashes, consistency checks, missing inputs (`results.json → _meta`) | provenance |

---

## RQ3 supplementary slides (slides 23–30, Q&A)

| # | Title | Shows | Evidence |
|---|---|---|---|
| 23 | Every document is a point in feature space | the earlier main-talk slide (unchanged animation, 5 clicks): one feature → 3-D synthetic cloud → one real 187-feature row | mixed (synthetic cloud labelled on the slide) |
| 24 | How PCA flattens a cloud | the earlier main-talk slide (6 clicks): PCA on the 60 synthetic documents | illustrative (labelled on the slide) |
| 25 | PCA on our rewrites | the earlier main-talk slide (4 clicks): real PCA on the paraphrase rewrites of an XSum subset (178 documents, 31 articles; on screen "XSum subset"), document-centred view; PCA is not the classifier | exploratory (badge) |
| 26 | Who is mistaken for whom (full corpus) | T3 confusion matrices (row shares; diagonal = recall) for char n-grams, word n-grams, stylometric and length only; recall T1 → T3; per-class F1 by round (char n-grams, stylometric) | actual |
| 27 | Train on one round, test on another | full-corpus cross-round 3 × 3 matrices (raw macro-F1) for char n-grams (train T1: 0.842 → test T3 0.884) and stylometric (0.769 → 0.816); leave-one-source-out ranges and typography controls (chance-corrected, Sam's tables) | actual |
| 28 | Is the strengthening just length? | raw gains, gain minus length-only gain, share of the remaining F1 gap closed (char 38%, word 37%, stylometric 28%, length 15%), length-matched gain and share surviving (83–88%), per-dataset consistency, the reweighting procedure, what it supports and does not | actual (sensitivity analysis labelled) |
| 29 | How a feature counts as distinctive | distinctive-feature counts at T3/T1 and at |d| ≥ 0.3 / 0.5 / 0.8, the v2 criterion, why it is stricter than v1 (9 of 18), selected paired d's against each competitor and T0 | actual |
| 30 | Statistical design and reproducibility | article-grouped CV, paired bootstrap, the full corpus (the same originals as RQ1 and RQ2), 7/7 tables reproduced exactly, refit 99.98% (33 near-ties in wp; cause not established), limitations, provenance of the RQ3 inputs | actual |

Q&A notes for each are in the slide's speaker notes (`slides.md`).

