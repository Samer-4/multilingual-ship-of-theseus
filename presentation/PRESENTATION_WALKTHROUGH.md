# Presentation walkthrough

A click-by-click description of the deck as implemented (`slides.md` + `components/`). Use it to write a speaking script synchronised with the animations without opening the Vue code. It is not the script itself; the speaker notes in `slides.md` hold a first draft of what to say.

**Conventions**

- *Click n* is the state Slidev reaches after the n-th press of → (or space). Going back plays the same step in reverse. Entering a slide from the next one shows its last state.
- Every number below is the one displayed on the slide, read from `data/results.json`, `data/examples.json` or `data/pca_rq3.json` (or computed in the component from those files). If the data files are regenerated, the numbers on the slides change with them. This document then needs the same update.
- **Evidence** uses the badge vocabulary of the deck: *actual* (a committed research result), *computed* (computed from research data for this deck), *exploratory* (computed for this deck as a visual exploration, not a research result), *illustrative* (a toy or synthetic example), *proposed* (a design with no results).
- Paraphraser colours and markers are fixed on every slide: ChatGPT green circle, PaLM blue square, Dipper orange triangle, Pegasus pink diamond. Ivory always means "the original (T0)", gold means "the thing to look at" (a match, a maximum, a principal component).

**Timing.** 8:10 of content + 1:50 buffer (the method slides are in the appendix).

| Section | Slides | Time |
|---|---|---|
| Intro | 1–3 | 1:00 |
| RQ1 | 4–6 | 1:20 |
| RQ2 | 7–10 | 1:50 |
| RQ3 | 11–14 | 2:00 |
| Multilingual | 15–16 | 1:00 |
| Conclusion | 17 | 1:00 |

---

## 1 · The Ship of Theseus

- **Section:** Intro · **Time:** 0:20 (cumulative 0:20) · **Clicks:** 4 · **Evidence:** original illustration (no data)
- **Initially visible:** full-bleed title slide. Left: "CS 6120 · Natural Language Processing", title *The Ship of Theseus*, subtitle *What remains of a text after it is rewritten?*, authors. Below: "ORIGINAL PLANKS REMAINING 42 / 42" and a row of four round markers T0–T3 (T0 dark wood, T1–T3 faint). Right: an SVG sailing ship whose hull is made of 42 dark (old) planks, sails and an ivory flag, waves underneath.

| Click | What happens |
|---|---|
| 1 | 14 old planks (a seeded random third of the hull) drop away and fade; 14 light new planks slide into their places. Counter counts 42 → 28. Marker T1 lights up. |
| 2 | The next 14 planks are replaced. Counter 28 → 14. T2 lights up. |
| 3 | The last 14 are replaced: no original plank remains. Counter 14 → 0. T3 lights up. |
| 4 | The question appears at the bottom: *"Every plank replaced. Is it still the same ship?"*, with the citation "after Plutarch, *Life of Theseus* 23". |

- **Intuition:** identity under gradual replacement; each round of planks = one round of paraphrasing.
- **Caveats:** none (metaphor only). The citation should be checked before presenting.
- **Transition:** "Now replace the ship with a document." The planks of slide 2 start where this hull was.

## 2 · What if the ship were a document?

- **Section:** Intro · **Time:** 0:20 (0:40) · **Clicks:** 4 · **Evidence:** actual (a real corpus chain; retention computed with the research definition)
- **Initially visible:** a simplified ship: an ivory sail and four stacked wooden planks in the middle of the stage.

| Click | What happens |
|---|---|
| 1 | The sail lifts away. The four planks stretch and flatten into four thin horizontal rules (the lines of a page). Row **T0** fades in word by word: *"Development of additive manufacturing in last decade greatly improves tissue engineering."* Right column counts up to **8/8 content words of T0**. |
| 2 | Row **T1** (ChatGPT's first rewrite): *"Additive manufacturing has greatly improved tissue engineering in the last decade."* Words that already existed in T0 physically slide down from the T0 row into their new positions; new words drop in with a small bounce. Counter: **6/8**. |
| 3 | Row **T2**: *"Over the past decade, additive manufacturing has made significant advancements in tissue engineering."* Same motion from the T1 row. Counter: **5/8**. |
| 4 | Row **T3**: *"Additive manufacturing has made significant advancements in tissue engineering in the past ten years."* Counter: **4/8**. |

- **Colour code (always visible once a row appears):** ivory = a T0 content word that is still present; green (ChatGPT) = a content word T0 did not have; grey = stop word, ignored by the metric. A legend sits at the bottom left; the caption at the bottom right reads "Real chain: sci_gen article sci_gen-694 (BigScience original), rewritten three times by ChatGPT. First sentence of each version."
- **Exact values:** retained T0 content words: T1 = additive, manufacturing, greatly, tissue, engineering, decade (lost: development, improves). T2 = decade, additive, manufacturing, tissue, engineering. T3 = additive, manufacturing, tissue, engineering. Retention 1.00 → 0.75 → 0.625 → 0.50.
- **Intuition:** content words are the planks. The meaning stays ("additive manufacturing advanced tissue engineering over a decade"), while the original words are replaced one by one. Note "improves" → "improved" counts as a lost plank: the metric is exact-word.
- **Caveats:** first sentence of each version only (full texts are longer). Retention here is raw, not on the retained scale. The T0 text is the BigScience-generated original of this article; its first sentence is shared with the other sources' versions. The example was chosen from 1,026 real chains whose retention falls at every round (`data/chain_candidates.json`, `scripts/find_chain_example.py`); it was picked for matching 8 → 6 → 5 → 4 with high meaning similarity (MPNet cosine to T0 ≥ 0.95 at every round).
- **Transition:** "We did this to tens of thousands of documents."

## 3 · 7 datasets · 7 sources · 4 paraphrasers · 3 rounds

- **Section:** Intro · **Time:** 0:20 (1:00) · **Clicks:** 4 · **Evidence:** actual counts
- **Initially visible:** heading only (empty stage).

| Click | What happens |
|---|---|
| 1 | "7 DATASETS · ORIGINALS": seven ivory bars grow, one per dataset, with counts: cmv 1,490 · eli5 3,066 · sci_gen 1,634 · tldr 2,333 · wp 1,922 · xsum 3,005 · yelp 3,232. |
| 2 | A fan of thin lines connects every dataset to "7 ORIGINAL SOURCES" (Human, BigScience, Eleuther-AI, LLAMA, OpenAI, PaLM, Tsinghua): "Human + 6 LLMs write one article each". |
| 3 | "4 PARAPHRASERS · 3 SUCCESSIVE ROUNDS": a T0 node branches into four chains (ChatGPT, PaLM, Dipper, Pegasus), each T1 → T2 → T3, drawn node by node. A small note: "RQ1 also scores intensity variants: Pegasus-slight, Dipper-low, Dipper-high". |
| 4 | Four statistics count up: **16,682** originals (completed by every paraphraser to T3) · **2,996** articles (the statistical unit for every CI) · **200,184** rewrites (4 paraphrasers × 3 rounds) · **583,870** scored text pairs (RQ1, incl. 3 intensity variants). |

- **Caveats:** only originals that every paraphraser completed to T3 are kept. The statistical unit is the article (2,996), and every CI resamples articles.
- **Transition:** into RQ1: "How do we measure what survives? Three lenses: wording, meaning, style."

## 4 · Wording goes first; meaning lasts longest

- **Section:** RQ1 · **Time:** 0:30 (1:30) · **Clicks:** 3 · **Evidence:** actual (7 datasets, 16,682 originals, 95% article-bootstrap CIs)
- **Initially visible:** four empty panels, T0 = 1: Wording · BLEU, Style, Meaning · BERTScore, Meaning · MPNet, and the scale note "Every metric is rescaled: 1 = identical to T0, 0 = as different as an unrelated original · bands: 95% CIs".

| Click | What happens |
|---|---|
| 1 | T0 → T1 segments draw. Caption: "Round 1 does most of the damage · 74–85% of the T3 BERTScore loss is already there at T1". |
| 2 | T2 and T3 draw; end labels; under each panel its T3 range: BLEU **0.07–0.31** "collapses", style **0.36–0.57** "fades", BERTScore **0.37–0.62** "only just above style", MPNet **0.68–0.86** "holds up best". |
| 3 | Caption: "Wording goes first; meaning lasts longest, but how long depends on the metric · BERTScore leads style by only +0.01 to +0.10 · Dipper changes the most · PaLM keeps the most wording and style". |

- **Caveats:** the retained-scale formulas are in the notes. BERTScore's lead over style is small (every CI excludes 0); ChatGPT's MPNet lead over PaLM is narrow (0.865 vs 0.854).

## 5 · Punctuation goes first; names and numbers thin out

- **Section:** RQ1 · **Time:** 0:25 (1:55) · **Clicks:** 2 · **Evidence:** actual (T3, retained scale, 7 datasets)
- **Initially visible:** paraphraser legend; left "STYLE KEPT AT T3" with five empty tracks (surface, function words, syntax, character, punctuation).

| Click | What happens |
|---|---|
| 1 | Four markers per family. Punctuation row framed gold. "Punctuation goes first, for every paraphraser · 0.18 (Dipper) to 0.39 (PaLM) of the original punctuation habits survive". |
| 2 | Right "FACTS KEPT AT T3": names (entities), numbers, sentences covered. "ChatGPT keeps the most facts; Dipper the fewest · Names kept: ChatGPT 81%, Dipper 38% · numbers: 65% vs 14% · Pegasus covers the most sentences but drops the names inside them · 75–97% of T3 rewrites trigger at least one content warning (heuristic flags)". |

- **Caveats:** entity and number recall are heuristics: a paraphrased name counts as a loss.

## 6 · How hard you paraphrase matters

- **Section:** RQ1 · **Time:** 0:25 (2:20) · **Clicks:** 2 · **Evidence:** actual (intensity settings and per-round edit rates)
- **Initially visible:** headings only.

| Click | What happens |
|---|---|
| 1 | Left "KEPT AT T3, BY PARAPHRASE STRENGTH": bars for wording / style / meaning: Pegasus slight 0.64 / 0.80 / 0.92, Pegasus full 0.26 / 0.47 / 0.80, Dipper low 0.32 / 0.64 / 0.88, Dipper default 0.07 / 0.36 / 0.68, Dipper high 0.00 / −0.23 / −0.11. "A light paraphrase keeps most of the text · Dipper's strongest setting ends no closer to the original than an unrelated text". |
| 2 | Right "WORDS CHANGED EACH ROUND": T0→T1, T1→T2, T2→T3 lines (ChatGPT 71 → 41 → 36%, PaLM 53 → 26 → 19%, Pegasus 53 → 39 → 33%, Dipper 88 → 86 → 83%). "Dipper never settles · It rewrites 83–88% of the words every round; the others slow down". |

- **Transition:** "ChatGPT keeps the meaning but rewrites in its own voice. Can we still tell who wrote the original?"

## 7 · Four classifiers guess the source

- **Section:** RQ2 · **Time:** 0:25 (2:45) · **Clicks:** 3 · **Evidence:** actual (one real item, eli5-16773, written by a Human; real features computed with `pilot.attribution`; real full-corpus predictions, vote over 5 repeats; `data/rq2_example.json`)
- **Initially visible:** "ELI5 ANSWER · WRITTEN BY A HUMAN · ORIGINAL (T0)" and the text, with the shared opening in grey ("removed before classifying"); four empty cards: Character n-grams (gold, headline), Word n-grams, Style rates, Length only.

| Click | What happens |
|---|---|
| 1 | Each card shows what it reads: char pieces ␣its␣, ␣alk, kali␣, ugh␣ · words farmers, already add, its not, though · style rates (words per sentence 6.8, letters per word 4.8, commas per token 0, capitalised .111) · length (27 words, 4 sentences, 6.8, 4.8). |
| 2 | Predictions: Human ✓, Human ✓, Human ✓, PaLM ✗. "Three of four name the human writer; length alone guesses PaLM." |
| 3 | The text becomes the third ChatGPT rewrite; the cards update (␣nev, eless, feas, ble␣ · nevertheless, feasible, alkaline substances, for example · 15.8, 5.5, .043, .048 · 63 words, 4 sentences); all four predictions become OpenAI ✗. "After three ChatGPT rewrites, all four say OpenAI." |

- **Caveats:** an illustrative pick (chosen because it shows the pattern); the n-grams shown occur in the text but are not the model's top weights.

## 8 · Paraphrasing weakens the source signal

- **Section:** RQ2 · **Time:** 0:30 (3:15) · **Clicks:** 2 · **Evidence:** actual (7 datasets pooled, char 2–5-grams, shared opening removed, 95% article-bootstrap CIs)
- **Initially visible:** an empty chart: source macro-F1 vs T0–T3, chance at 0.14, "originals 0.70" at T0, footnote "char n-grams · 16,682 originals, 7 datasets · the opening every text shares with the human article is removed".

| Click | What happens |
|---|---|
| 1 | Four curves draw: T1 / T2 / T3 = ChatGPT 0.304 / 0.281 / **0.258** · PaLM 0.425 / 0.386 / **0.370** · Dipper 0.389 / 0.329 / **0.296** · Pegasus 0.521 / 0.476 / **0.456**. "Round 1 removes most of the signal; it keeps falling to T3". |
| 2 | Right "Source signal kept at T3 · share of the originals' lead over chance": Pegasus **56%**, PaLM 41%, Dipper 28%, ChatGPT **21%**. "Pegasus keeps about half; ChatGPT about a fifth · Pegasus keeps the most in every dataset; ChatGPT the least in 6 of 7". |

## 9 · The leftover source signal is mostly text length

- **Section:** RQ2 · **Time:** 0:25 (3:40) · **Clicks:** 3 · **Evidence:** actual (full corpus, macro-F1 at T3; originals at T0)
- **Initially visible:** legend (full text · length only · cut to 50 words), axis, chance line, rows for originals and each paraphraser.

| Click | What happens |
|---|---|
| 1 | Full-text bars: originals 0.70, ChatGPT 0.26, PaLM 0.37, Dipper 0.30, Pegasus 0.46. |
| 2 | Dashed length-only bars: 0.42, 0.19, 0.26, 0.30, 0.35. "Length alone gets most of the way · For Dipper the text adds nothing: gain 0.00 at T3". |
| 3 | Faded "cut to 50 words" bars: 0.50, 0.16, 0.22, 0.19, 0.34. "Cut to 50 words, only Pegasus keeps a clear signal · ChatGPT, PaLM and Dipper fall to 0.16–0.22, near chance (0.14)". |

- **Caveats:** truncation doesn't remove length completely (short texts, sentence statistics), so cut originals still reach 0.50.

## 10 · ChatGPT relabels its input as its own family

- **Section:** RQ2 · **Time:** 0:30 (4:10) · **Clicks:** 4 · **Evidence:** actual (T3, char n-grams, shared opening removed)
- **Initially visible:** "TEXTS ATTRIBUTED TO OPENAI · TRUE SOURCE NOT OPENAI" with dataset rows (eli5, cmv, wp, tldr, sci_gen, xsum, yelp, all 7).

| Click | What happens |
|---|---|
| 1 | Originals bars: 1–10% per dataset, 4% overall. |
| 2 | ChatGPT T3 bars: eli5 74%, cmv 70%, wp 67%, tldr 56%, sci_gen 54%, xsum 47%, yelp 33%, all **55%**. "In every dataset: a systematic relabelling, not noise". |
| 3 | Right "Does PaLM do the same? · attributed to PaLM · true source not PaLM": originals 5%, PaLM T3 16%, Dipper T3 19%. "No: Dipper rewrites look more like PaLM than PaLM's do". |
| 4 | Captions dim; the question appears: *"What if the original identity is not simply disappearing, but being replaced?"* |

- **Transition:** the question itself → RQ3: "Can we identify the paraphraser?"

## 11 · Every document is a point in feature space

- **Section:** RQ3 · **Time:** 0:20 (4:30) · **Clicks:** 5 · **Evidence:** mixed. Clicks 0–4 are illustrative (60 synthetic documents, `data/illustrative_cloud.ts`; label at top right: "illustrative: synthetic documents, 3 features"). Click 5 shows actual dimensionality and one real feature row.
- **Initially visible:** left, a schematic card "DOCUMENT A" (grey text lines) with an arrow to an empty column vector. Caption: "A document is a list of numbers: its features."

| Click | What happens |
|---|---|
| 1 | First vector entry: **20.5** average sentence length (words). An axis "sentence length" (0–30 ticks) draws from the origin; document A appears as a gold point at 20.5 on it. Caption: "One feature: the document is a position on a line." |
| 2 | Second entry: **12.2** punctuation (marks per 100 words). A vertical axis "punctuation" (0–20) draws; the point rises to (20.5, 12.2); dashed guides show its coordinates. Caption: "Two features: a point in a plane." |
| 3 | Third entry: **30.4** nouns (per 100 words). A third axis "nouns" draws while the camera turns from a flat front view to a 3/4 view; the point moves into depth. Caption: "Three features: a point in 3-D space. Each feature is one dimension." |
| 4 | Guides vanish; 59 more (synthetic) documents fade in as grey points; the camera keeps turning slowly so the cloud's 3-D shape is visible. Caption: "Sixty documents: a cloud of points. Similar documents sit close together." |
| 5 | The three vector entries dim. "Our rewrites have **187** features each · 2,136 rewrites in the RQ3 cohort · 187 axes". A thin strip of 187 coloured cells grows (one real ChatGPT T3 rewrite, standardised: blue below average, gold above). In the plot, 187 grey axes sprout from the centre in all directions and the cloud dims. Caption: "187 features: a 187-dimensional cloud. We cannot draw it, so we need a projection." |

- **Intuition:** a feature = a dimension; a text = a point; many texts = a cloud; 187 dimensions cannot be seen directly.
- **Caveats:** the three features, their values and the cloud are synthetic. The 187-axis "hedgehog" is a picture of high dimensionality, not data. The strip is real (`pca_rq3.json → matrix_sample`, z-scores clipped to ±3).
- **Transition:** slide 12 opens on exactly this cloud and camera (without the 187 axes): "So how do we look at it?"

## 12 · How PCA flattens a cloud

- **Section:** RQ3 · **Time:** 0:35 (5:05) · **Clicks:** 6 · **Evidence:** illustrative (the same 60 synthetic documents; standardisation, correlation matrix, eigenvectors, variances and projections computed exactly in the component). Label at bottom right: "illustrative: the 60 synthetic documents of the previous slide · PCA computed exactly".
- **Initially visible:** the 3-D cloud on its three raw feature axes (same camera as the end of slide 11). Left: a five-step recipe, all steps dimmed.

| Click | What happens |
|---|---|
| 1 | Step 1 lights: "Centre the cloud on its mean (and put every feature in standard-deviation units)". A gold ✚ "mean" appears inside the cloud. The axes' origin slides from the corner to the mean and the axes extend both ways; each axis is rescaled to SD units (labels gain "(z)"); tick labels fade. |
| 2 | Step 2 lights. A dashed gold line through the centre; every point casts a small gold "shadow" onto it. The line turns, sweeping through several directions: a readout on the left shows the spread of the shadows ("variance along the line", % of total) and a "best so far" marker. It overshoots the maximum, swings back and locks: solid gold, labelled **PC1**, **67%** of the variance. |
| 3 | Step 3 lights. A second, pale-gold candidate line turns while always staying perpendicular to PC1 (its shadows shown), then locks as **PC2**, **26%**. The readout is replaced by "PC1 67% + PC2 26% = **92%** of the variance kept · the third direction (8%) is what we drop". |
| 4 | Step 4 lights. A translucent gold plane spanned by PC1 and PC2 grows out of the centre; every point drops along a dotted line onto it, leaving an ivory projected point; the original points fade. |
| 5 | Step 5 lights. The camera turns until the plane faces the audience (PC1 horizontal, PC2 vertical). The 3-D axes, lines and original points fade; a framed 2-D scatter appears with axes "PC1 · 67% of the variance" and "PC2 · 26%" and SD tick labels. This *is* the ordinary 2-D PCA plot of the 60 points. |
| 6 | Recipe dims. Only now the compact equations: Σ = X̃ᵀX̃/(n−1), Σwₖ = λₖwₖ, Z = X̃[w₁ w₂] (w₁, w₂ coloured like the gold directions); legend line for the symbols; the key sentence "PCA finds the directions along which the data varies most, so a high-dimensional cloud can be seen in two." and "It never sees labels. It is a lens for looking, not the classifier." |

- **Intuition:** PCA = turn a line (then a plane) to keep as much spread as possible, then look straight at it. 3 dimensions → 2, keeping 92% of the variance.
- **Exact values (from the synthetic cloud):** eigenvalue shares 66.6%, 25.7%, 7.8% (displayed rounded).
- **Caveats:** illustrative data. PCA is unsupervised: it uses no paraphraser labels and does not try to separate groups.
- **Transition:** "Now the real cloud: 187 dimensions, 2,136 rewrites."

## 13 · PCA on our rewrites

- **Section:** RQ3 · **Time:** 0:30 (5:35) · **Clicks:** 4 · **Evidence:** exploratory (real PCA computed for this deck from the research features, `scripts/compute_pca.py`; not a committed research result)
- **Initially visible:** left, a scatter of all **2,136** real rewrites in grey (178 documents × 4 paraphrasers × T1–T3), positioned by the raw PCA. Axes "PC1 · 5.9% of the variance", "PC2 · 3.8%"; under the frame "full range shown: no point clipped". Right: "187 stylometric features per rewrite → 2 components · 2,136 rewrites = 178 documents × 4 paraphrasers × 3 rounds · matched XSum cohort, 31 articles · PCA fitted once, without labels". Caption: "Each dot is one real rewrite… Together they hold only 9.7% of the variance."

| Click | What happens |
|---|---|
| 1 | The points take their paraphraser colours (shapes were already there), a legend appears, and four large markers show each paraphraser's centre. Caption: "Coloured by paraphraser (colours added after the fit): the centres differ a little, but the four clouds overlap heavily." |
| 2 | All but three documents dim. For each of the three, a ✚ marks the mean of its 12 rewrites and thin spokes connect the ✚ to them; the 12 rewrites sit together. Caption: "Why? A document's rewrites stay close together… What a text is about moves its style features more than who rewrote it." |
| 3 | Every point shifts by its own document's mean (the three ✚ glide to the origin, spokes shrink with them); on the same axes the whole cloud contracts; all points return to full opacity. Caption: "Remove each document's own mean (no paraphraser labels used): x̃_{d,j} = x_{d,j} − x̄_d. Same axes: the cloud contracts." |
| 4 | PCA is refitted on the centred features: points move to their new coordinates; axis labels change to "refitted PC1 · 5.3%", "refitted PC2 · 4.8%" (blue); the note under the frame changes to "zoom: central 99.5% · 9 of 2,136 rewrites lie outside". ChatGPT's centre and rewrites move clearly away from the others; Pegasus leans the opposite way; PaLM and Dipper stay close. Caption: "Refit PCA on the centred features: with document content removed, the paraphrasers' centres move apart and their rewrites lean into different regions." A dotted box: "Exploratory view, computed for this talk. It is not part of the RQ3 experiment and does not prove identifiability on its own: these two components keep 10.1% of the centred variance. The quantitative test is the classifier on all 187 features (next slide)." |

- **Procedure (verified in `compute_pca.py`):** median imputation and standardisation fitted on the 2,136 paraphrase texts; raw PCA fitted on them. For the centred view, each document's mean over its 12 paraphrase rows (4 paraphrasers × 3 rounds) is subtracted in standardised feature space, and PCA is refitted. "Document" = one source-specific original (178 documents from 31 articles). Click 3 is exact because PCA is linear: shifting by the document mean in feature space equals shifting by its mean position in the raw PC plane.
- **Caveats:** 2-D views hold ~10% of the variance; colours are applied after fitting. Document-centring needs all of a document's rewrites, so it is a visualisation device, not something the classifier does. The last view is a disclosed zoom: 9 extreme rewrites are clipped by the frame, never pinned to its edge.
- **Transition:** "Pictures suggest; the classifier measures."

## 14 · The rewriter leaves its own signature

- **Section:** RQ3 · **Time:** 0:35 (6:10) · **Clicks:** 4 · **Evidence:** actual (matched XSum cohort: 178 documents, 31 articles; chance 0.25)
- **Initially visible:** axes "Which paraphraser wrote it? macro-F1 by round" (T1–T3), chance line 0.25; footer note "Matched XSum cohort: 178 documents · 31 articles · 2,136 rewritten texts · 5 folds × 5 shufflings · 95% article-bootstrap CIs (≈ ±0.04). Full-corpus RQ3 has not been run yet."

| Click | What happens |
|---|---|
| 1 | Model lines draw with CI whiskers: stylometric 0.669 / 0.701 / **0.728**, char n-grams 0.631 / 0.662 / 0.670, word n-grams 0.429 / 0.477 / 0.503, length only 0.511 / 0.556 / 0.573 (end labels 0.73, 0.67, 0.50, 0.57). |
| 2 | The TF-IDF lines dim; the band between stylometric and length-only is shaded. Note: "Length alone already reaches 0.51–0.57. Style features add +0.15 to +0.16 on top of it." |
| 3 | Lines return; "Train on one round, test on each" (stylometric): a 3 × 3 heatmap fills: train T1 → test T1 0.65, T2 0.68, T3 **0.71** (ringed); train T2 → 0.65, 0.68, 0.72; train T3 → 0.66, 0.69, 0.75. Note: "Trained on T1, it scores higher on T3 (0.71 vs 0.65): the same fingerprint, stronger." |
| 4 | "F1 per paraphraser" (stylometric, pooled T1–T3): ChatGPT 0.78, PaLM 0.55, Dipper 0.71, Pegasus 0.76; then "vs round-trip translators (chance-corrected): stylometric +0.21 [0.15, 0.26] · char n-grams −0.05 [−0.10, 0.01]". |

- **Caveats:** one dataset (XSum), 31 articles, so adjacent-round CIs overlap. Part of the fingerprint is length. The paraphraser-vs-translator difference holds for stylometric features but not for char n-grams (−0.05, CI includes 0). Full-corpus RQ3 is not yet available.
- **Transition:** "Everything so far stayed in English. What happens across languages?"

## 15 · Can linguistic identity cross languages?

- **Section:** Multilingual · **Time:** 0:30 (6:40) · **Clicks:** 4 · **Evidence:** proposed (design only; no forward-translation experiment has been run)
- **Initially visible:** heading only.

| Click | What happens |
|---|---|
| 1 | "ENGLISH ORIGINALS": four document cards slide in, tagged Human or AI. |
| 2 | Five language columns appear: Spanish (es), French* (fr), German* (de), Chinese* (zh), Arabic* (ar); copies of the cards fly into every column, keeping their Human/AI tags. |
| 3 | The tags are outlined; key: "authorship label: who wrote the English original. Carried over: this is what we want to detect." Then a small diamond stamp appears on every translated card; key: "translator fingerprint: added by the MT system (RQ3: translators are identifiable). A confound to control." |
| 4 | Note: "Forward translation, scored in the target language. Kept separate from the completed EN → ES → EN round trips. * placeholder language, to be confirmed." |

- **Caveats:** languages other than Spanish, the translators, the Human-vs-AI task and the metric are placeholders (`data/manual/multilingual_extension.json`).
- **Transition:** "How would we test it?"

## 16 · Three ways to test cross-lingual detection

- **Section:** Multilingual · **Time:** 0:30 (7:10) · **Clicks:** 4 · **Evidence:** proposed (all result slots empty)
- **Initially visible:** heading only.

| Click | What happens |
|---|---|
| 1 | Condition 1 panel: train English → test English (the reference); a train → test glyph, a chance line at 0.5 and one dashed "?" slot per language. |
| 2 | Condition 2: train English → test target language (zero-shot); empty slots. |
| 3 | Condition 3: train target → test target; empty slots. |
| 4 | Contrast lines: "2 vs 1: does the authorship signal survive translation without retraining?" · "3 vs 2: is the signal still there if the detector learns the target language, or did translation erase it?" · controls (article-grouped splits; translator identity tracked) · "Dashed slots: not run. Task: Human vs AI · metric macro-F1." |

- **Caveats:** a design, not a finding. Filling `conditions[*].results` in the JSON and running `npm run data` turns the slots into bars with CIs automatically.
- **Transition:** "Back to the ship."

## 17 · What remains of the ship?

- **Section:** Conclusion · **Time:** 1:00 (8:10) · **Clicks:** 4 · **Evidence:** summary only (no numbers on the slide; the qualified numbers are in the speaker notes). No badge.
- **Initially visible:** the ship from slide 1, in the same position, but with every plank new (light wood) and the original ivory flag on the mast. Left: "CONCLUSION", *What remains of the ship?*, "Every plank replaced: 0 of 42 originals remain".

| Click | What happens |
|---|---|
| 1 | "RQ1 · **Meaning survives.**" slides in. A gold outline (with a soft glow) traces the hull's shape: the form persists although every plank is new. |
| 2 | "RQ2 · **Original style fades.**" The ivory flag slides down the mast and disappears. |
| 3 | "RQ3 · **New fingerprints emerge.**" A new flag rises: a solid muted-gold field with a small navy fingerprint whorl. |
| 4 | Everything on the left dims; the hull glow fades. The closing sentence appears across the bottom and stays: *"A document can preserve what it says while losing the identity of who said it."* |

- **Qualifications (speaker notes, not on screen):** meaning: MPNet keeps 0.68–0.86 vs BLEU 0.07–0.31, and BERTScore is only +0.01 to +0.10 above style. Style/source: style 0.36–0.57; source macro-F1 0.70 → 0.26–0.46; 55% of ChatGPT rewrites attributed to OpenAI. Fingerprints: paraphraser identified at about 0.67–0.73 (chance 0.25), rising with rounds, matched XSum cohort, partly length.
- **Flag design:** a plain gold field with a fingerprint whorl (nested broken ellipses), chosen so it does not resemble any national, political, religious or social-movement flag. It stands only for "a new linguistic identity".
- **Transition:** end of talk; "Thank you". Supplementary slides follow.

---

## Appendix: method slides

Moved out of the main talk (every group shares this setup). Same content as before; no time budget.

### A1 (slide 18) · BLEU counts shared words; BERTScore matches meaning

- **Section:** RQ1 · **Clicks:** 4 · **Evidence:** illustrative (toy pairs; BLEU computed in the component and checked against sacrebleu 2.5.1; BERTScore cells are real roberta-large layer-17 cosines and the score is bert_score 0.3.12's own output)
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

### A2 (slide 19) · Style is how something is written

- **Section:** RQ1 · **Clicks:** 3 · **Evidence:** illustrative → actual (real spaCy parse of a toy sentence; actual ChatGPT T3 family scores)
- **Initially visible:** the toy sentence *"However, the old ship still sails the same sea."* as boxed tokens.

| Click | What happens |
|---|---|
| 1 | POS tags appear under each token; punctuation framed blue, function words gold, "sails" ivory with its character 3-grams; a key, and "+ sentence and word length · measured on every whole text, then T0 is compared with each rewrite". |
| 2 | "CHATGPT · T3": five family bars on a 0 (like an unrelated text) to 1 (same as T0) scale: surface **0.40**, punctuation **0.33**, function words **0.45**, syntax **0.56**, character **0.54**. |
| 3 | Punctuation is marked "most fragile"; a dashed "mean" line; **STYLE 0.45**: "the mean of the five families: ChatGPT keeps under half of the original style." |

- **Caveats:** the 11 underlying comparison measures are in the speaker notes; everything fitted uses held-out reference texts.
- **Transition:** "So what survives three rounds?"

### A3 (slide 20) · Train on originals, test on unseen articles

- **Section:** RQ2 · **Clicks:** 4 · **Evidence:** schematic → actual (full-corpus T0 confusion matrix)
- **Initially visible:** 15 article columns; T0 holds each article's 7 source versions, T1–T3 the 4 paraphrasers' rewrites.

| Click | What happens |
|---|---|
| 1 | Three articles move to a "held-out articles" zone. "Split by article: all texts of an article stay on one side." |
| 2 | Training originals framed gold, training rewrites dim. "Train on originals only: the classifier never sees a rewrite." |
| 3 | Held-out T0–T3 framed white. "Test on unseen articles: their originals and every paraphrase round. 5 folds × 5 repeats · a separate classifier for each dataset." |
| 4 | Right: the real 7 × 7 matrix "Originals: true source → predicted source" (row %, diagonal Human 65, BigScience 81, Eleuther-AI 84, LLAMA 53, OpenAI 89, PaLM 61, Tsinghua 55). "macro-F1 **0.70** on originals · chance 0.14 · macro-F1 averages the F1 of the 7 sources, so every source counts equally." |

- **Caveats:** the matrix pools 7 datasets × 5 repeats (83,410 predictions); char n-grams, shared opening removed. LLaMA, Tsinghua and Human are confused most.

## Supplementary slides (Q&A only, ≤ 1 click each)

| # | Title | Shows | Evidence |
|---|---|---|---|
| S1 | Every metric at T3 | all RQ1 metrics (lexical, semantic, style, information) on the retained scale per paraphraser | actual; information metrics are heuristic warnings |
| S2 | Retained attribution at T3, per dataset | heatmap of retained source attribution, dataset × paraphraser | actual |
| S3 | Where every number comes from | inputs with hashes, consistency checks, missing inputs (`results.json → _meta`) | provenance |
