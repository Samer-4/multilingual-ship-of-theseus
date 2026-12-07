# Presentation walkthrough

A click-by-click description of the deck as implemented (`slides.md` + `components/`). Use it to write a speaking script synchronised with the animations without opening the Vue code. It is not the script itself; the speaker notes in `slides.md` hold a first draft of what to say.

**Conventions**

- *Click n* is the state Slidev reaches after the n-th press of → (or space). Going back plays the same step in reverse. Entering a slide from the next one shows its last state.
- Every number below is the one displayed on the slide, read from `data/results.json`, `data/examples.json` or `data/pca_rq3.json` (or computed in the component from those files). If the data files are regenerated, the numbers on the slides change with them. This document then needs the same update.
- **Evidence** uses the badge vocabulary of the deck: *actual* (a committed research result), *computed* (computed from research data for this deck), *exploratory* (computed for this deck as a visual exploration, not a research result), *illustrative* (a toy or synthetic example), *proposed* (a design with no results).
- Paraphraser colours and markers are fixed on every slide: ChatGPT green circle, PaLM blue square, Dipper orange triangle, Pegasus pink diamond. Ivory always means "the original (T0)", gold means "the thing to look at" (a match, a maximum, a principal component).

**Timing.** 9:00 of content + 1:00 buffer.

| Section | Slides | Time |
|---|---|---|
| Intro | 1–3 | 1:00 |
| RQ1 | 4–8 | 2:00 |
| RQ2 | 9–12 | 2:00 |
| RQ3 | 13–16 | 2:00 |
| Multilingual | 17–18 | 1:00 |
| Conclusion | 19 | 1:00 |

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

## 4 · BLEU counts shared n-grams

- **Section:** RQ1 · **Time:** 0:25 (1:25) · **Clicks:** 5 · **Evidence:** illustrative (toy pair, computed in the component and checked against sacrebleu 2.5.1)
- **Initially visible:** reference (T0) *"the old ship sailed across the dark sea"* and candidate (T1) *"the old ship sailed over the sea"* as plain text.

| Click | What happens |
|---|---|
| 1 | Both sentences split into boxed tokens; lengths appear: r = 8, c = 7. |
| 2 | 1-gram row: the candidate's 7 words as chips; the 6 found in the reference turn gold, "over" greys out; matching tokens in both sentences get gold frames; bar fills to **6/7 = 0.857**. A one-line note explains clipping (a word counts at most as often as in the reference; "the the the…" example, Papineni et al. 2002). |
| 3 | 2-, 3- and 4-gram rows fill the same way: **3/6 = 0.500**, **2/5 = 0.400**, **1/4 = 0.250**. The clipping note stays until the next click. |
| 4 | Clipping note fades. The four precision values light up gold, then merge into one bar labelled "combine the four" (**0.455**); only then the formula appears: exp(¼ Σ log pₙ) = 0.455, with "geometric mean: one zero makes it zero". |
| 5 | The geometric-mean row dims. "Check length": two bars, candidate 7 vs reference 8, then BP = e^(1−r/c) = **0.867** ("shorter than the reference: penalised"); that row dims too. The score appears large: **BLEU 0.394** = 0.867 × 0.455 · sacrebleu 0.394 ✓. A plain-English line: "many exact words and short phrases are shared, few longer ones (1 = identical wording, 0 = no 4-word phrase in common)". |

- **Intuition:** BLEU only rewards exact surface overlap: our measure of wording. Longer n-grams reward preserved word order.
- **Caveats:** sentence-level toy example; the research computes BLEU per document pair and reports it on the retained scale (slide 7).
- **Transition:** "BLEU sees no similarity between 'ship' and 'vessel'. BERTScore does."

## 5 · BERTScore matches tokens by meaning, not spelling

- **Section:** RQ1 · **Time:** 0:30 (1:55) · **Clicks:** 5 · **Evidence:** actual model output for a toy pair (roberta-large, layer 17, bert_score 0.3.12, no idf)
- **Initially visible:** reference *"The old ship crossed the stormy sea."* (tokenised: The · old · ship · crossed · the · storm·y · sea · .) and candidate *"An ancient vessel sailed across rough waters."* as boxed tokens.

| Click | What happens |
|---|---|
| 1 | Under every token a schematic "barcode" grows (a stand-in for its 1,024-number contextual vector). Panel text: "Each token becomes a vector… Similar meanings point in similar directions. Barcodes are schematic." |
| 2 | The cosine-similarity matrix fills cell by cell (rows = candidate tokens, columns = reference tokens; brighter gold = more similar; values printed). Two thin strips frame it: the sentence markers ⟨s⟩ and ⟨/s⟩. The cell vessel × ship gets a gold frame; the panel replaces the first text with "Compare every pair… vessel vs ship = 0.95" and the cosine formula. |
| 3 | Precision: each candidate row's maximum gets a white ring; the maxima fly to a "best" column on the right (0.96, 0.90, 0.95, 0.91, 0.94, 0.91, 0.92, 1.00); white arcs connect each candidate word to its best reference word (vessel → ship, ancient → old, waters → sea…). Panel: "P = mean_i max_j cos = **0.937**"; the previous panel text dims. |
| 4 | Recall: rings and arcs dim; each reference column's maximum gets a dashed blue ring and drops to a "best" row (.96 .90 .95 .94 .99 .91 .91 .92 1.0). The second "the" finds its best match in the ⟨s⟩ strip (0.99). Panel: "R = **0.943**" plus a note explaining ⟨s⟩/⟨/s⟩: bert_score never scores them, but a word may match them. |
| 5 | "F₁ = 2PR/(P+R) = **0.940** · identical to bert_score.score ✓". Then the rescaling: (F₁ − b)/(1 − b) with b = 0.831 (the typical score of unrelated text) → **0.645**, and the plain-English reading: "No word is shared, yet the pair sits 64% of the way from unrelated text (0) to an identical sentence (1)." |

- **Intuition:** words are matched by meaning (vector direction), not spelling; precision = how well the candidate is covered by the reference, recall = the reverse.
- **Reconciliation (resolved):** the slide reproduces bert_score exactly, including the boundary markers as match targets. Over word tokens only, recall would be 0.932 and F1 0.934; those numbers are kept in `examples.json` and in the speaker notes.
- **Caveats:** toy sentence pair; the research uses long-document windows and reports rescaled F1 on the retained scale. The local bert_score is 0.3.12, while the team standard names the 0.3.13 baseline.
- **Transition:** "Meaning is one thing. How it is written is another: style."

## 6 · Style is a vector of habits, compared with T0

- **Section:** RQ1 · **Time:** 0:30 (2:25) · **Clicks:** 6 · **Evidence:** mixed. Stage A is illustrative (a real spaCy parse of a toy sentence); stages B and C are actual (ChatGPT T3 means, `style_components_T3.csv`).
- **Initially visible:** the sentence *"However, the old ship still sails the same sea."* as boxed tokens.

| Click | What happens |
|---|---|
| 1 | Part-of-speech tags drop under each token (ADV PUNCT DET ADJ NOUN ADV VERB DET ADJ NOUN PUNCT). |
| 2 | Dependency arcs draw from heads to dependents with labels (advmod, punct, det, amod, nsubj, dobj…). |
| 3 | Highlight key: punctuation boxes turn blue; function words ("However", "the", "still", "the") gold; "sails" ivory, with its character 3-grams (␣sa, sai, ail, ils, ls␣) sliding in. |
| 4 | **Stage A:** a stage ribbon appears ("A · features of one text → B · compare T0 with T3: 11 measures → each on the retained scale → C · 5 family means → 1 style score"), with A highlighted. Arcs dim. Five feature columns appear with this sentence's values: surface (sentence length 9, mean word length 4.11, capitalisation 0.11), punctuation (0.091 commas and 0.091 full stops per token), function words ("however" 0.11, "the" 0.22, "still" 0.11 per word), syntax (ADV 0.18, PUNCT 0.18, advmod 0.18), character (5 3-grams in "sails", + 2–4-gram TF-IDF). Note: "Illustrative inputs, measured on this one sentence. RQ1 measures them on every whole text (T0 and each rewrite) and then compares T0 with Tk." |
| 5 | **Stage B:** ribbon highlights B. The feature table lifts away; 11 comparison measures appear as dots on 0–1 tracks (labelled "0 = unrelated · 1 = same as T0"), real ChatGPT T3 means: surface z-cosine 0.40 · punctuation z-cosine 0.33, L1 distance 0.33 · function words z-cosine 0.43, raw cosine 0.51, Burrows' Δ 0.40 · syntax POS z-cos 0.55, POS JSD 0.63, dependency JSD 0.49 · character 2–4-gram TF-IDF 0.54, 3-gram cosine 0.53. |
| 6 | **Stage C:** ribbon highlights C. Family-mean bars grow: surface **0.401**, punctuation **0.328**, function words **0.449**, syntax **0.555**, character **0.536**. Then "STYLE **0.454** = ⅕(0.401 + 0.328 + 0.449 + 0.555 + 0.536)" and the plain-English line: "ChatGPT's T3 rewrites keep about 45% of the way from an unrelated text's style back to the original's. Punctuation is the most fragile family." Footnote: real means over 16,682 originals (reported 0.454); all fitting uses held-out reference texts. |

- **Intuition:** style = how something is written; it is compared, never measured on one text alone; averaging families first stops overlapping measures from counting twice.
- **Caveats:** stage A's features are illustrative inputs (rates on one sentence). The RQ1 function-word list is the 100 most frequent stop words of held-out reference texts. Stage A shows Samer's list. Distances (L1, JSD, Δ) are flipped by the retained formula, so higher is always "more like T0".
- **Transition:** "Every measure lives on its own scale. To compare them we need one scale."

## 7 · Normalize to "identical" and "unrelated"

- **Section:** RQ1 · **Time:** 0:10 (2:35) · **Clicks:** 2 · **Evidence:** actual floors (XSum), illustrative example values
- **Initially visible:** three raw axes with their own ranges: MPNet cosine (0–1), BERTScore F1 rescaled (−0.4–1), word edit rate (distance, 0–1.4). On each: a hollow ring "unrelated" at the XSum floor (MPNet **0.14**, BERTScore **−0.18**, word edit rate **1.06**), an ivory dot "identical", and a gold example value (0.85, 0.55, 0.45).

| Click | What happens |
|---|---|
| 1 | All three axes slide and stretch so the rings align on one dashed vertical line (0) and the ivory dots on another (1); the distance axis flips direction. The gold dots ride along. A shared axis appears: "RETAINED · 0 = unrelated T0 text · 1 = identical to T0". |
| 2 | The gold labels extend to show the converted values (0.85 → **0.83**, 0.55 → **0.62**, 0.45 → **0.58** retained). The two formulas appear with colour-coded terms (gold score, grey floor, ivory 1): similarity (s − floor)/(1 − floor), distance (floor − d)/floor. Plain-English line: "retained 0.62 means the rewrite sits 62% of the way from an unrelated text (0) to an identical copy (1)." |

- **Caveats:** floors are per-dataset means of 200 unrelated T0 pairs (median for word edit rate); XSum shown. Retained values can be negative.
- **Transition:** "Now every metric speaks the same language: the results."

## 8 · Wording and style decay; meaning is more resilient

- **Section:** RQ1 · **Time:** 0:25 (3:00) · **Clicks:** 3 · **Evidence:** actual (all 7 datasets, 16,682 originals, 95% article-bootstrap CIs)
- **Initially visible:** three empty panels (Wording · BLEU, Style · combined score, Meaning · BERTScore F1), y = retained (0–1), x = T0–T3, with every paraphraser's T0 point at 1.

| Click | What happens |
|---|---|
| 1 | The T0 → T1 segments draw in every panel (CI bands are present but very narrow). Round 1 does most of the damage. |
| 2 | T1 → T2 → T3 segments draw; end labels appear (PaLM, ChatGPT, Pegasus, Dipper). |
| 3 | The T3 endpoints fly down onto one shared "RETAINED AT T3" axis, one row per metric, and a fourth row, **Meaning · MPNet cosine**, is added. Takeaways appear on the right. |

- **Exact values at T3 (ChatGPT / PaLM / Dipper / Pegasus):** BLEU 0.171 / 0.308 / 0.071 / 0.261 · style 0.454 / 0.565 / 0.356 / 0.470 · BERTScore 0.552 / 0.619 / 0.369 / 0.534 · MPNet 0.865 / 0.854 / 0.685 / 0.805.
- **Takeaways as displayed:** "Wording collapses BLEU 0.07–0.31 · Style fades too 0.36–0.57 · Meaning is most resilient MPNet 0.68–0.86". Then the smaller text: "How much depends on the metric and the paraphraser: BERTScore leads style only by +0.01 to +0.10 (Dipper to ChatGPT; every 95% CI excludes 0). Round 1 does most of the damage."
- **Intuition:** the order wording < style < meaning holds for every paraphraser, but the size of the meaning-vs-style gap depends on the meaning metric.
- **Caveats:** do not overstate BERTScore vs style (+0.0137 Dipper, +0.0534 PaLM, +0.0634 Pegasus, +0.0985 ChatGPT). Round 1 accounts for 71–90% of the T3 loss (chrF). Dipper changes the most on every metric; PaLM keeps the most wording and style, ChatGPT keeps the most MPNet meaning.
- **Transition:** ChatGPT keeps the meaning but rewrites in its own voice. "If the style changes, can we still tell who wrote the original?" → RQ2.

## 9 · From text to features

- **Section:** RQ2 · **Time:** 0:25 (3:25) · **Clicks:** 5 · **Evidence:** illustrative (toy TF-IDF corpus with sklearn's formula; the 187-feature composition is counted from the real column list)
- **Initially visible:** heading only.

| Click | What happens |
|---|---|
| 1 | "character n-grams of 'ship' (char_wb, 2–5)": chips appear row by row: 2: ␣s sh hi ip p␣ · 3: ␣sh shi hip ip␣ · 4: ␣shi ship hip␣ · 5: ␣ship ship␣. |
| 2 | "word n-grams (1–2)": the old ship sails · the old, old ship, ship sails. |
| 3 | TF-IDF, intuition first. A 3 × 7 table (texts "the old ship sails", "the ship sails on and on", "the new ship"; words and, new, old, on, sails, ship, the) shows **raw counts**. A blue row appears: "used by … of 3 texts" (1 1 1 1 2 3 3). The counts cross-fade into **weights** and the cells colour gold: "the old ship sails" → old 0.66, sails 0.50, ship 0.39, the 0.39; "the ship sails on and on" → on 0.75, and 0.44, sails 0.34, ship 0.26, the 0.26; "the new ship" → new 0.77, ship 0.45, the 0.45. Only then: "A word weighs most when it is frequent in this text and rare in the others" and the formula w = (1 + ln tf)·(ln((1+N)/(1+df)) + 1), with the rarity factor in blue like the df row. |
| 4 | TF-IDF dims. "187 stylometric features per text": a bar split into surface 8 · punctuation 17 · function words 100 · POS tags 17 · dependencies 45. |
| 5 | Four representation slabs: X char 2–5-grams (n × ≤ 200,000, TF-IDF, headline model) · X word 1–2-grams (vocabulary, TF-IDF) · X stylometric (n × 187, standardised) · X length only (n × 4, control) → "one logistic regression per representation". |

- **Caveats:** the real models drop n-grams seen in fewer than 2 texts; the toy keeps everything.
- **Transition:** "How do we train and test without cheating?"

## 10 · Train on originals, test on unseen articles

- **Section:** RQ2 · **Time:** 0:25 (3:50) · **Clicks:** 4 · **Evidence:** illustrative/schematic (protocol of `docs/protocol_rq2.md`)
- **Initially visible:** 15 schematic article columns; row T0 = 7 ivory source stripes per article, rows T1–T3 = 2 × 2 paraphraser-coloured squares.

| Click | What happens |
|---|---|
| 1 | Fold tags f1–f5 appear under the columns; the columns of one fold slide right into a dashed "held-out articles" zone, the rest close ranks as "training articles". |
| 2 | The training T0 cells get gold frames, training T1–T3 fade (never used); a gold line runs down to "Logistic regression, trained on **T0 originals only**" and "It learns one weight per feature for each of the 7 sources." (C = 10 TF-IDF / 1 stylometric, balanced class weights, never tuned). |
| 3 | The held-out T0–T3 cells get white frames row by row; a line flows to an illustrative probability chart "p(source \| held-out text)" with 7 bars (OpenAI highest) and "highest = the prediction". Only then the softmax formula appears with "Softmax turns the 7 scores into probabilities that sum to 1; the highest wins." |
| 4 | A 5 × 5 grid of cells fills one by one ("25 train/test splits · 5 folds × 5 shufflings"), and the protocol text: "Split by article… always on one side. 5 folds × 5 shufflings (seed 6120) · each of the 7 datasets has its own classifiers · macro-F1 over 7 sources, chance 0.143". |

- **Caveats:** 15 articles and the probability bars are schematic, not data.
- **Transition:** "How do we score the predictions?"

## 11 · Precision, recall, F1 and macro-F1

- **Section:** RQ2 · **Time:** 0:30 (4:20) · **Clicks:** 4 · **Evidence:** mixed (toy 3-class example → Samer's real 7 × 7 counts)
- **Initially visible:** an empty 3 × 3 confusion matrix (true Human / LLM A / LLM B × predicted), diagonal tinted.

| Click | What happens |
|---|---|
| 1 | 12 dots fly from the left into their true × predicted cells (gold = correct, grey = wrong); counts appear: [[4, 1, 0], [2, 2, 0], [0, 1, 2]]. |
| 2 | Gold frame on the "predicted Human" column → precision_Human = 4/6 = **0.67**; then a blue frame on the "true Human" row → recall_Human = 4/5 = **0.80**. |
| 3 | Precision and recall dim. F₁ = 2PR/(P+R) and per-class F1: Human **0.73**, LLM A **0.50**, LLM B **0.80**; macro-F₁ = (1/K) Σ F₁,k = **0.68**, with a plain-English explanation (accuracy here 0.67, chance = 1/K). |
| 4 | The toy dims. The real 7 × 7 matrix (XSum originals, char n-grams, 985 predictions, row-normalised) fills in; diagonal percentages: Human 46, BigScience 64, Eleuther-AI 49, LLAMA 16, OpenAI 68, PaLM 27, Tsinghua 32. "macro-F1 **0.43** vs chance 0.14: about 3× better than guessing · Samer's matched XSum run (193 documents, 31 articles, full text)". |

- **Caveats:** the real matrix comes from Samer's translator-study run (193 documents, full text), not the 178-document paraphrase analysis. Full-corpus originals reach 0.70 (slide 12).
- **Transition:** "Now apply that to paraphrases."

## 12 · Paraphrasing erases the source

- **Section:** RQ2 · **Time:** 0:40 (5:00) · **Clicks:** 4 · **Evidence:** actual (7 datasets pooled, char 2–5-grams, shared opening removed, 95% article-bootstrap CIs)
- **Initially visible:** an empty chart: source macro-F1 vs T0–T3, a dashed chance line at 0.14, the originals' point labelled "originals 0.70" at T0.

| Click | What happens |
|---|---|
| 1 | Four curves draw with CI bands and points: T1 / T2 / T3 = ChatGPT 0.305 / 0.281 / **0.259** · PaLM 0.426 / 0.386 / **0.370** · Dipper 0.390 / 0.329 / **0.296** · Pegasus 0.522 / 0.477 / **0.456**; end labels (Pegasus 0.46, PaLM 0.37, Dipper 0.30, ChatGPT 0.26). |
| 2 | Dotted "ghost" lines: a length-only classifier on the same texts. Note: "Dipper at T3: the text model gains 0.00 over length alone." |
| 3 | Right panel "Texts attributed to OpenAI · true source not OpenAI · T3 · all 7 datasets": bars Originals (T0) **4%**, ChatGPT T3 **55%**, PaLM T3 18%, Dipper T3 6%, Pegasus T3 6%; note "ChatGPT relabels its input as its own family. 33% (yelp) to 74% (eli5) across datasets." |
| 4 | Notes dim; the question appears: *"What if the original identity is not simply disappearing, but being replaced?"* |

- **Caveats:** takeover is available for T3 only in the full-corpus results.
- **Transition:** the question itself → RQ3: "Can we identify the paraphraser?"

## 13 · Every document is a point in feature space

- **Section:** RQ3 · **Time:** 0:20 (5:20) · **Clicks:** 5 · **Evidence:** mixed. Clicks 0–4 are illustrative (60 synthetic documents, `data/illustrative_cloud.ts`; label at top right: "illustrative: synthetic documents, 3 features"). Click 5 shows actual dimensionality and one real feature row.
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
- **Transition:** slide 14 opens on exactly this cloud and camera (without the 187 axes): "So how do we look at it?"

## 14 · How PCA flattens a cloud

- **Section:** RQ3 · **Time:** 0:35 (5:55) · **Clicks:** 6 · **Evidence:** illustrative (the same 60 synthetic documents; standardisation, correlation matrix, eigenvectors, variances and projections computed exactly in the component). Label at bottom right: "illustrative: the 60 synthetic documents of the previous slide · PCA computed exactly".
- **Initially visible:** the 3-D cloud on its three raw feature axes (same camera as the end of slide 13). Left: a five-step recipe, all steps dimmed.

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

## 15 · PCA on our rewrites

- **Section:** RQ3 · **Time:** 0:30 (6:25) · **Clicks:** 4 · **Evidence:** exploratory (real PCA computed for this deck from the research features, `scripts/compute_pca.py`; not a committed research result)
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

## 16 · The rewriter leaves its own signature

- **Section:** RQ3 · **Time:** 0:35 (7:00) · **Clicks:** 4 · **Evidence:** actual (matched XSum cohort: 178 documents, 31 articles; chance 0.25)
- **Initially visible:** axes "Which paraphraser wrote it? macro-F1 by round" (T1–T3), chance line 0.25; footer note "Matched XSum cohort: 178 documents · 31 articles · 2,136 rewritten texts · 5 folds × 5 shufflings · 95% article-bootstrap CIs (≈ ±0.04). Full-corpus RQ3 has not been run yet."

| Click | What happens |
|---|---|
| 1 | Model lines draw with CI whiskers: stylometric 0.669 / 0.701 / **0.728**, char n-grams 0.631 / 0.662 / 0.670, word n-grams 0.429 / 0.477 / 0.503, length only 0.511 / 0.556 / 0.573 (end labels 0.73, 0.67, 0.50, 0.57). |
| 2 | The TF-IDF lines dim; the band between stylometric and length-only is shaded. Note: "Length alone already reaches 0.51–0.57. Style features add +0.15 to +0.16 on top of it." |
| 3 | Lines return; "Train on one round, test on each" (stylometric): a 3 × 3 heatmap fills: train T1 → test T1 0.65, T2 0.68, T3 **0.71** (ringed); train T2 → 0.65, 0.68, 0.72; train T3 → 0.66, 0.69, 0.75. Note: "Trained on T1, it scores higher on T3 (0.71 vs 0.65): the same fingerprint, stronger." |
| 4 | "F1 per paraphraser" (stylometric, pooled T1–T3): ChatGPT 0.78, PaLM 0.55, Dipper 0.71, Pegasus 0.76; then "vs round-trip translators (chance-corrected): stylometric +0.21 [0.15, 0.26] · char n-grams −0.05 [−0.10, 0.01]". |

- **Caveats:** one dataset (XSum), 31 articles, so adjacent-round CIs overlap. Part of the fingerprint is length. The paraphraser-vs-translator difference holds for stylometric features but not for char n-grams (−0.05, CI includes 0). Full-corpus RQ3 is not yet available.
- **Transition:** "Everything so far stayed in English. What happens across languages?"

## 17 · Can linguistic identity cross languages?

- **Section:** Multilingual · **Time:** 0:30 (7:30) · **Clicks:** 4 · **Evidence:** proposed (design only; no forward-translation experiment has been run)
- **Initially visible:** heading only.

| Click | What happens |
|---|---|
| 1 | "ENGLISH ORIGINALS": four document cards slide in, tagged Human or AI. |
| 2 | Five language columns appear: Spanish (es), French* (fr), German* (de), Chinese* (zh), Arabic* (ar); copies of the cards fly into every column, keeping their Human/AI tags. |
| 3 | The tags are outlined; key: "authorship label: who wrote the English original. Carried over: this is what we want to detect." Then a small diamond stamp appears on every translated card; key: "translator fingerprint: added by the MT system (RQ3: translators are identifiable). A confound to control." |
| 4 | Note: "Forward translation, scored in the target language. Kept separate from the completed EN → ES → EN round trips. * placeholder language, to be confirmed." |

- **Caveats:** languages other than Spanish, the translators, the Human-vs-AI task and the metric are placeholders (`data/manual/multilingual_extension.json`).
- **Transition:** "How would we test it?"

## 18 · Three ways to test cross-lingual detection

- **Section:** Multilingual · **Time:** 0:30 (8:00) · **Clicks:** 4 · **Evidence:** proposed (all result slots empty)
- **Initially visible:** heading only.

| Click | What happens |
|---|---|
| 1 | Condition 1 panel: train English → test English (the reference); a train → test glyph, a chance line at 0.5 and one dashed "?" slot per language. |
| 2 | Condition 2: train English → test target language (zero-shot); empty slots. |
| 3 | Condition 3: train target → test target; empty slots. |
| 4 | Contrast lines: "2 vs 1: does the authorship signal survive translation without retraining?" · "3 vs 2: is the signal still there if the detector learns the target language, or did translation erase it?" · controls (article-grouped splits; translator identity tracked) · "Dashed slots: not run. Task: Human vs AI · metric macro-F1." |

- **Caveats:** a design, not a finding. Filling `conditions[*].results` in the JSON and running `npm run data` turns the slots into bars with CIs automatically.
- **Transition:** "Back to the ship."

## 19 · What remains of the ship?

- **Section:** Conclusion · **Time:** 1:00 (9:00) · **Clicks:** 4 · **Evidence:** summary only (no numbers on the slide; the qualified numbers are in the speaker notes). No badge.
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

## Supplementary slides (Q&A only, ≤ 1 click each)

| # | Title | Shows | Evidence |
|---|---|---|---|
| S1 | Every metric at T3 | all RQ1 metrics (lexical, semantic, style, information) on the retained scale per paraphraser | actual; information metrics are heuristic warnings |
| S2 | Round-trip translation keeps more | EN → ES → EN translation vs paraphrase on the same 178 XSum originals (RQ1 metrics and RQ2 retained attribution) | actual; one dataset, one language pair, 31 articles |
| S3 | Retained attribution at T3, per dataset | heatmap of retained source attribution, dataset × paraphraser | actual |
| S4 | Where every number comes from | inputs with hashes, consistency checks, missing inputs (`results.json → _meta`) | provenance |
