# Presentation walkthrough

A click-by-click description of the deck as implemented (`slides.md` + `components/`). Use it to write a speaking script synchronised with the animations without opening the Vue code. It is not the script itself; the speaker notes in `slides.md` hold a first draft of what to say.

**Conventions**

- *Click n* is the state Slidev reaches after the n-th press of → (or space). Going back plays the same step in reverse. Entering a slide from the next one shows its last state.
- Every number below is the one displayed on the slide, read from `data/results.json`, `data/examples.json`, `data/fingerprint_example.json`, `data/pca_rq3.json` or, in Part II, `data/degree_zero.json` (or computed in the component from those files). If the data files are regenerated, the numbers on the slides change with them. This document then needs the same update.
- No slide in the active deck carries a badge. Illustrative parts of the RQ3 slides (probability bars, article blocks, the shuffled matrix, synthetic clouds) are labelled on the slide itself.
- Paraphraser colours and markers are fixed on every slide: ChatGPT green circle, PaLM blue square, Dipper orange triangle, Pegasus pink diamond. Ivory always means "the original (T0)", gold means "the thing to look at" (a match, a maximum, a principal component).
- Footers carry only a concise citation, image credit or method note where one is needed; most slides have none. The data and code behind each slide (file paths, notebooks, result keys) are kept, not shown, in the slide's `provenance:` frontmatter field.
- Dataset identifiers are shown with their names (CMV, ELI5, SciGen, TL;DR, WP, XSum, Yelp; `theme/tokens.ts → DATASET_LABEL`).

**Structure and timing.** The complete team talk: two complementary investigations, kept scientifically separate. **Part I · Paraphrasing and authorial identity** (slides 1–13: intro, RQ1, RQ2, RQ3 and the ship conclusion). **Part II · Translation and truth** (slides 14–23, Shushruth Vijay Kallutla, from pull request #2 at commit `dbcae44`). The talk ends on his Part II conclusion (slide 23). The collective conclusion that followed it is archived in `archive/collective-conclusion/`. There are no supplementary slides in the active deck; they are archived in `archive/supplementary/` (with their walkthrough sections).

| Section | Slides | Allocated | Cumulative |
|---|---|---|---|
| Intro | 1–3 | 1:00 | 1:00 |
| RQ1 | 4–5 | 0:55 | 1:55 |
| RQ2 | 6–8 | 1:25 | 3:20 |
| RQ3 | 9–12 | 2:00 | 5:20 |
| Part I conclusion | 13 | 1:00 | 6:20 |
| Part II · Translation and truth | 14–23 | 6:00 | 12:20 |

**The allocated total is 12:20, 2:20 over the 10:00 limit (2:50 over a 9:30 target).** Part I, including its conclusion, takes 6:20; Part II as submitted takes 6:00, so with a 30-second buffer Part II would have 3:10. The speaker notes are first drafts and run longer than the allocations if read verbatim (about 18:00 in total at 150 words a minute, Part II about 9:20). Reductions are a team decision; nothing was cut.

---

## 1 · The Ship of Theseus

- **Section:** Intro · **Time:** 0:20 (cumulative 0:20) · **Clicks:** 4
- **Initially visible:** full-bleed title slide. Left: "CS 6120 · Natural Language Processing", title *The Ship of Theseus*, subtitle *What remains of a text after it is rewritten?*, and the three authors in one line: "Sam Wong · Samer Ahmed · Shushruth Vijay Kallutla". Below: "ORIGINAL PLANKS REMAINING 42 / 42" and a row of four round markers T0–T3 (T0 dark wood, T1–T3 faint). Right: an SVG sailing ship whose hull is made of 42 dark (old) planks, sails and an ivory flag, waves underneath.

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

- **Section:** Intro · **Time:** 0:20 (0:40) · **Clicks:** 4
- **Initially visible:** a simplified ship: an ivory sail and four stacked wooden planks in the middle of the stage.

| Click | What happens |
|---|---|
| 1 | The sail lifts away. The four planks stretch and flatten into four thin horizontal rules (the lines of a page). Row **T0** fades in word by word: *"Development of additive manufacturing in last decade greatly improves tissue engineering."* Right column counts up to **8/8 content words of T0**. |
| 2 | Row **T1** (ChatGPT's first rewrite): *"Additive manufacturing has greatly improved tissue engineering in the last decade."* Words that already existed in T0 physically slide down from the T0 row into their new positions; new words drop in with a small bounce. Counter: **6/8**. |
| 3 | Row **T2**: *"Over the past decade, additive manufacturing has made significant advancements in tissue engineering."* Same motion from the T1 row. Counter: **5/8**. |
| 4 | Row **T3**: *"Additive manufacturing has made significant advancements in tissue engineering in the past ten years."* Counter: **4/8**. |

- **Colour code (always visible once a row appears):** ivory = a T0 content word that is still present; green (ChatGPT) = a content word T0 did not have; grey = stop word, ignored by the metric. A legend sits at the bottom left; the caption at the bottom right reads "A real example: one SciGen article (BigScience original), rewritten three times by ChatGPT. First sentence of each version." (The chain is sci_gen-694; see `provenance` in `slides.md`.)
- **Exact values:** retained T0 content words: T1 = additive, manufacturing, greatly, tissue, engineering, decade (lost: development, improves). T2 = decade, additive, manufacturing, tissue, engineering. T3 = additive, manufacturing, tissue, engineering. Retention 1.00 → 0.75 → 0.625 → 0.50.
- **Intuition:** content words are the planks. The meaning stays ("additive manufacturing advanced tissue engineering over a decade"), while the original words are replaced one by one. Note "improves" → "improved" counts as a lost plank: the metric is exact-word.
- **Caveats:** first sentence of each version only (full texts are longer). Retention here is raw, not on the retained scale. The T0 text is the BigScience-generated original of this article; its first sentence is shared with the other sources' versions. The example was chosen from 1,026 real chains whose retention falls at every round (`data/chain_candidates.json`, `scripts/find_chain_example.py`); it was picked for matching 8 → 6 → 5 → 4 with high meaning similarity (MPNet cosine to T0 ≥ 0.95 at every round).
- **Transition:** "We did this to tens of thousands of documents."

## 3 · 7 datasets · 7 sources · 4 paraphrasers · 3 rounds

- **Section:** Intro · **Time:** 0:20 (1:00) · **Clicks:** 4
- **Initially visible:** heading only (empty stage).

| Click | What happens |
|---|---|
| 1 | "7 DATASETS · ORIGINALS": seven ivory bars grow, one per dataset, with counts: CMV 1,490 · ELI5 3,066 · SciGen 1,634 · TL;DR 2,333 · WP 1,922 · XSum 3,005 · Yelp 3,232 (dataset names, not the corpus identifiers). |
| 2 | A fan of thin lines connects every dataset to "7 ORIGINAL SOURCES" (Human, BigScience, Eleuther-AI, LLAMA, OpenAI, PaLM, Tsinghua): "Human + 6 LLMs write one article each". |
| 3 | "4 PARAPHRASERS · 3 SUCCESSIVE ROUNDS": a T0 node branches into four chains (ChatGPT, PaLM, Dipper, Pegasus), each T1 → T2 → T3, drawn node by node. A small note: "RQ1 also scores intensity variants: Pegasus-slight, Dipper-low, Dipper-high". |
| 4 | Four statistics count up: **16,682** originals (completed by every paraphraser to T3) · **2,996** articles (the statistical unit for every CI) · **200,184** rewrites (4 paraphrasers × 3 rounds) · **583,870** scored text pairs (RQ1, incl. 3 intensity variants). |

- **Caveats:** only originals that every paraphraser completed to T3 are kept. The statistical unit is the article (2,996), and every CI resamples articles.
- **Transition:** into RQ1: "How do we measure what survives? Three lenses: wording, meaning, style."

## 4 · Wording goes first; meaning lasts longest

- **Section:** RQ1 · **Time:** 0:30 (1:30) · **Clicks:** 3
- **Initially visible:** four empty panels, T0 = 1: Wording · BLEU, Style, Meaning · BERTScore, Meaning · MPNet, and the scale note "Every metric is rescaled: 1 = identical to T0, 0 = as different as an unrelated original · bands: 95% CIs".

| Click | What happens |
|---|---|
| 1 | T0 → T1 segments draw. Caption: "Round 1 does most of the damage · 74–85% of the T3 BERTScore loss is already there at T1". |
| 2 | T2 and T3 draw; end labels; under each panel its T3 range: BLEU **0.07–0.31** "collapses", style **0.36–0.57** "fades", BERTScore **0.37–0.62** "only just above style", MPNet **0.68–0.86** "holds up best". |
| 3 | Caption: "Wording goes first; meaning lasts longest, but how long depends on the metric · BERTScore leads style by only +0.01 to +0.10 · Dipper changes the most · PaLM keeps the most wording and style". |

- **Caveats:** the retained-scale formulas are in the notes. BERTScore's lead over style is small (every CI excludes 0); ChatGPT's MPNet lead over PaLM is narrow (0.865 vs 0.854).

## 5 · Punctuation goes first; names and numbers thin out

- **Section:** RQ1 · **Time:** 0:25 (1:55) · **Clicks:** 2
- **Initially visible:** paraphraser legend; left "STYLE KEPT AT T3" with five empty tracks (surface, function words, syntax, character, punctuation).

| Click | What happens |
|---|---|
| 1 | Four markers per family. Punctuation row framed gold. "Punctuation goes first, for every paraphraser · 0.18 (Dipper) to 0.39 (PaLM) of the original punctuation habits survive". |
| 2 | Right "FACTS KEPT AT T3": names (entities), numbers, sentences covered. "ChatGPT keeps the most facts; Dipper the fewest · Names kept: ChatGPT 81%, Dipper 38% · numbers: 65% vs 14% · Pegasus covers the most sentences but drops the names inside them · 75–97% of T3 rewrites trigger at least one content warning (heuristic flags)". |

- **Caveats:** entity and number recall are heuristics: a paraphrased name counts as a loss.

## 6 · Four classifiers guess the source

- **Section:** RQ2 · **Time:** 0:25 (2:20) · **Clicks:** 3
- **Initially visible:** "ELI5 ANSWER · WRITTEN BY A HUMAN · ORIGINAL (T0)" and the text, with the shared opening in grey ("removed before classifying"); four empty cards: Character n-grams (gold, headline), Word n-grams, Style rates, Length only.

| Click | What happens |
|---|---|
| 1 | Each card shows what it reads: char pieces ␣its␣, ␣alk, kali␣, ugh␣ · words farmers, already add, its not, though · style rates (words per sentence 6.8, letters per word 4.8, commas per token 0, capitalised .111) · length (27 words, 4 sentences, 6.8, 4.8). |
| 2 | Predictions: Human ✓, Human ✓, Human ✓, PaLM ✗. "Three of four name the human writer; length alone guesses PaLM." |
| 3 | The text becomes the third ChatGPT rewrite; the cards update (␣nev, eless, feas, ble␣ · nevertheless, feasible, alkaline substances, for example · 15.8, 5.5, .043, .048 · 63 words, 4 sentences); all four predictions become OpenAI ✗. "After three ChatGPT rewrites, all four say OpenAI." |

- **Caveats:** an illustrative pick (chosen because it shows the pattern); the n-grams shown occur in the text but are not the model's top weights.

## 7 · Paraphrasing weakens the source signal

- **Section:** RQ2 · **Time:** 0:30 (2:50) · **Clicks:** 2
- **Initially visible:** an empty chart: source macro-F1 vs T0–T3, chance at 0.14, "originals 0.70" at T0, footnote "char n-grams · 16,682 originals, 7 datasets · the opening every text shares with the human article is removed".

| Click | What happens |
|---|---|
| 1 | Four curves draw: T1 / T2 / T3 = ChatGPT 0.304 / 0.281 / **0.258** · PaLM 0.425 / 0.386 / **0.370** · Dipper 0.389 / 0.329 / **0.296** · Pegasus 0.521 / 0.476 / **0.456**. "Round 1 removes most of the signal; it keeps falling to T3". |
| 2 | Right "Source signal kept at T3 · share of the originals' lead over chance": Pegasus **56%**, PaLM 41%, Dipper 28%, ChatGPT **21%**. "Pegasus keeps about half; ChatGPT about a fifth · Pegasus keeps the most in every dataset; ChatGPT the least in 6 of 7". |

## 8 · ChatGPT relabels its input as its own family

- **Section:** RQ2 · **Time:** 0:30 (3:20) · **Clicks:** 4
- **Initially visible:** "TEXTS ATTRIBUTED TO OPENAI · TRUE SOURCE NOT OPENAI" with dataset rows (eli5, cmv, wp, tldr, sci_gen, xsum, yelp, all 7).

| Click | What happens |
|---|---|
| 1 | Originals bars: 1–10% per dataset, 4% overall. |
| 2 | ChatGPT T3 bars: eli5 74%, cmv 70%, wp 67%, tldr 56%, sci_gen 54%, xsum 47%, yelp 33%, all **55%**. "In every dataset: a systematic relabelling, not noise". |
| 3 | Right "Does PaLM do the same? · attributed to PaLM · true source not PaLM": originals 5%, PaLM T3 16%, Dipper T3 19%. "No: Dipper rewrites look more like PaLM than PaLM's do". |
| 4 | Captions dim; the question appears: *"What if the original identity is not simply disappearing, but being replaced?"* |

- **Transition:** the question itself → RQ3: "Can we identify the paraphraser?"

## RQ3 · Rewriter fingerprints (slides 9–12)

RQ3 asks: given a rewritten document, can we identify which paraphraser produced it, and which linguistic fingerprints make that possible? Paraphrasing only: four slides, 2:00 (3:20 → 5:20), built on the full-corpus results (Sam's run plus the extended analysis). The feature-space / PCA slides and the RQ3 detail are in the supplementary section. Numbers come from `data/results.json → rq3_full` (built from `data/sources/rq3_full/`) and `data/fingerprint_example.json`. The translation material that was briefly part of this section is archived in `archive/translation/` (Part II covers translation).

## 9 · Can we identify the rewriter?

- **Section:** RQ3 · **Time:** 0:25 (3:45) · **Clicks:** 5 · **Evidence:** mixed (illustrative pipeline, labelled on the slide; actual counts and settings)
- **Initially visible:** "RQ2 asked: who wrote the original? RQ3 asks: which model rewrote the text?"

| Click | What happens |
|---|---|
| 1 | Four rewritten-text cards slide in (ChatGPT, PaLM, Dipper, Pegasus; colour = true label). Note: "The model sees the rewritten text alone: no original, no paraphraser name, no T0 comparison." (The column heads read "REWRITTEN TEXT (T1–T3)", "THE FOUR RQ2 REPRESENTATIONS", "SPLIT BY ARTICLE", "ONE CLASSIFIER EACH".) |
| 2 | Counters run up along the bottom: **16,682** original documents · **2,996** article groups · **200,184** rewritten texts · **7** datasets · **4** paraphrasers · **3** rewriting rounds. |
| 3 | Fan-out to four separate lanes: Character n-grams (TF-IDF of character 2–5-grams), Word n-grams (TF-IDF of word 1–2-grams), Stylometric features (187 rates per text), Length only (control; 4 length numbers, dashed). |
| 4 | "Split by article": ten article blocks (each 4 paraphrasers × 3 rounds) move intact, eight into "training articles (4 folds)", two into "held-out articles (1 fold)". Note: "All 12 rewrites of an article stay on one side. 5 folds × 1 repeat · per dataset · train on T1–T3, score each round on the held-out articles"; label "illustrative blocks · 1 block = 1 article". |
| 5 | One "logistic regression" box per lane; four probability bars each (illustrative, for one Dipper text): char, word and stylometric put Dipper highest (gold label), the length-only control picks Pegasus. The Dipper card is ringed. Gold label "Illustrative probabilities, not model output"; note: "Multinomial logistic regression, balanced classes; C = 10 (TF-IDF), C = 1 (features); highest probability = prediction (shown for one Dipper text)." |

- **Caveats:** the four representations are separate experiments, not one combined input. Probabilities are illustrative (the cached predictions store labels only). Full corpus: 5 folds × 1 repeat (the earlier matched XSum run used 5 × 5).
- **Transition:** "How well does it work, and does it change with rewriting?"

## 10 · The fingerprint strengthens with every rewrite

- **Section:** RQ3 · **Time:** 0:30 (4:15) · **Clicks:** 4 · **Evidence:** actual (full corpus, 7 datasets pooled; raw macro-F1; chance 0.25)
- **Initially visible:** axes (raw macro-F1, 0.2–1.0; T1–T3), dashed "uniform guessing 0.25 (4 classes)"; footer "All 7 datasets pooled · 200,184 rewrites (66,728 per round) · 5 article-grouped folds × 1 repeat · 95% CIs ≤ ±0.004, smaller than the markers"; under the axis: "No T0 point: no paraphraser identity exists before the first rewrite."

| Click | What happens |
|---|---|
| 1 | Three lines draw with their (tiny) CI whiskers: char n-grams 0.839 / 0.881 / **0.900**, word n-grams 0.808 / 0.859 / 0.878, stylometric 0.771 / 0.813 / 0.836. |
| 2 | The dashed length-only control draws: 0.483 / 0.531 / 0.559. Note: "Length alone carries real signal (0.48 → 0.56), but the linguistic representations reach far higher." |
| 3 | The other lines dim; a ring marks char n-grams at T3; callout "char n-grams at T3: 0.90 macro-F1". |
| 4 | Lines return; panel "T3 − T1, paired article bootstrap (raw macro-F1 · 95% CI · same resampled articles for T1 and T3)": char +0.061 [+0.058, +0.064], word +0.070 [+0.067, +0.073], stylometric +0.065 [+0.061, +0.068], length only +0.076 [+0.072, +0.080], each "↑ in 7 / 7 datasets". Note: "Length only gains the most in absolute terms (+0.076 vs +0.061 to +0.070), from a far lower level." |

- **Caveats:** 0.90 is macro-F1, not accuracy. Do not claim the linguistic models improve more in absolute terms (length gains the most). The length-adjusted analyses are a sensitivity analysis (supplementary).
- **Transition:** "Which features does a classifier actually use?"

## 11 · What is the classifier actually learning?

- **Section:** RQ3 · **Time:** 0:30 (4:45) · **Clicks:** 4 · **Evidence:** mixed (illustrative matrix and predictions, labelled on the slide; actual scores and bars)
- **Initially visible:** an illustrative 6-document × 17-feature matrix grouped into POS · DEP · FUNC · PUNCT · LEN, each row marked with its true paraphraser; along the bottom, a faint four-step strip: "① a trained classifier scores held-out documents → ② shuffle one feature family → ③ score again → ④ bigger drop = more reliance". Each step lights up (gold number, white text) at the click of the same number.

| Click | What happens |
|---|---|
| 1 | Predictions appear for the six documents (5 ✓, 1 ✗, illustrative). Score: "raw macro-F1 on the held-out folds: **0.807**". |
| 2 | The POS columns are outlined in gold; each document's POS block moves as one piece to another row (a small marker shows whose values they were). Note: "shuffle the POS columns across documents, together · every other column stays". |
| 3 | Predictions update (3 ✓, 3 ✗, illustrative). "with POS shuffled: **0.573** (drop 0.234)". |
| 4 | The matrix dims; ranked bars "Drop in raw macro-F1 when a family is shuffled (stylometric classifier · held-out folds · T1–T3 pooled · 7 datasets · mean of 5 shuffles)": POS tags **0.234**, dependency labels 0.228, function words 0.204, punctuation 0.126, word length / lexical diversity 0.088, typography 0.081, sentence length 0.047, with thin dataset-range lines. Note lists syntactic distance and depth 0.007 · capitalisation 0.006, and "Explains the stylometric classifier only: predictive reliance, not causation. Families overlap, so the drops do not add up." |

- **Caveats:** it explains the stylometric classifier, not the n-gram models; overlapping families (e.g. the `cc` label and CCONJ) share information. The importance analysis refits Sam's fold models (99.98% agreement with his predictions).
- **Transition:** "So what does each paraphraser actually do?"

## 12 · Four paraphrasers, different linguistic fingerprints

- **Section:** RQ3 · **Time:** 0:35 (5:20) · **Clicks:** 6 · **Evidence:** mixed (one real example; actual aggregates)
- **Initially visible:** "ORIGINAL (T0) · Yelp review · written by LLAMA" (the key yelp-34509 is in `data/fingerprint_example.json`) and the gold label "Real corpus text · verbatim opening sentences", the full original text (verbatim): *not the typical mexi food.... this place is more like gourmet style mexi food. and delicious. way out in east mesa (the boon docks as far as I'm concerned), this place is worth the drive. the sopas de mariscos are a favorite of mine.*

| Click | What happens |
|---|---|
| 1 | Four T3 cards branch out (ChatGPT, PaLM, Dipper, Pegasus), each with the first whole sentences of its third rewrite, verbatim ("…" where the text continues). Each card's statistics block (revealed below) is tagged "aggregate · all T3 rewrites, 7 datasets". |
| 2 | ChatGPT: "restaurant", "traditional", "deliciousness" highlighted (words ≥ 8 letters). Stats: **21 distinctive features** · words 5.17 characters on average vs 4.62 in the originals · also lower auxiliary verbs, lower nominal subjects [nsubj]. |
| 3 | Dipper: its curly quotes and apostrophes and "very" highlighted. Stats: **29 distinctive features**, 24 of them not typographic · ’ 0.98 per 100 tokens vs 0.00–0.12 for the others · "but" 0.71 per 100 words vs 0.26–0.38. |
| 4 | Pegasus: its four sentence ends highlighted (it has no commas); the original's comma is highlighted for contrast. Stats: **34 distinctive features** · 13.3 words per sentence vs 18.4–18.9 · commas 1.99 per 100 tokens vs 4.35–5.32. |
| 5 | PaLM: **0 features pass the strict test** · still identified: char n-gram recall 0.78 at T3 · through combinations we have not isolated. |
| 6 | Bottom-left: "Distinctive = a paired difference from each of the other three paraphrasers on the same documents. Whether it moved away from the original (T0) is tested separately." and "The texts are one real document (verbatim excerpts) illustrating the aggregate tendencies, not proof that every rewrite behaves this way. Aggregates: T3, all 7 datasets." Then, in gold under the cards: *"Repeated paraphrasing does not only erase the author's style: it adds the rewriter's own."* |

- **Example provenance:** `data/fingerprint_example.json` (dataset yelp, source LLAMA, key yelp-34509, T0 `original`, T3 `chatgpt_chatgpt_chatgpt`, `palm_palm_palm`, `dipper_dipper_dipper`, `pegasus(full)_pegasus(full)_pegasus(full)`); chosen with `scripts/find_fingerprint_example.py` from the 16,682-original cohort: the excerpts and the full texts must follow the aggregate directions; all five texts are byte-identical to the texts the RQ3 experiment used.
- **Caveats:** "24 of 29 not typographic": the other five are four curly-quote marks and the em dash. PaLM's zero means no single feature passes the strict test, not that it has no fingerprint. Which feature combinations drive its identification is not established.
- **Transition:** "Back to the ship" (the Part I conclusion).

## 13 · What remains of the ship? (Part I conclusion)

- **Section:** Conclusion · **Time:** 1:00 (6:20, end of Part I) · **Clicks:** 4
- **Initially visible:** the ship from slide 1, in the same position, but with every plank new (light wood) and the original ivory flag on the mast. Left: "PART I · CONCLUSION", *What remains of the ship?*, "Every plank replaced: 0 of 42 originals remain".

| Click | What happens |
|---|---|
| 1 | "RQ1 · **Meaning survives.**" slides in. A gold outline (with a soft glow) traces the hull's shape: the form persists although every plank is new. |
| 2 | "RQ2 · **Original style fades.**" The ivory flag slides down the mast and disappears. |
| 3 | "RQ3 · **New fingerprints emerge.**" A new flag rises: a solid muted-gold field with a small navy fingerprint whorl. |
| 4 | Everything on the left dims; the hull glow fades. The closing sentence appears across the bottom and stays: *"A document can preserve what it says while losing the identity of who said it."* |

- **Qualifications (speaker notes, not on screen):** meaning: MPNet keeps 0.68–0.86 vs BLEU 0.07–0.31, and BERTScore is only +0.01 to +0.10 above style. Style/source: style 0.36–0.57; source macro-F1 0.70 → 0.26–0.46; 55% of ChatGPT rewrites attributed to OpenAI. Fingerprints (full corpus, 7 datasets): the paraphraser is identified at macro-F1 0.84 after one rewrite and 0.90 after three (character n-grams, chance 0.25); length alone carries part of the signal (0.48 → 0.56). The obsolete matched-cohort range (0.67–0.73) is no longer used.
- **Flag design:** a plain gold field with a fingerprint whorl (nested broken ellipses), chosen so it does not resemble any national, political, religious or social-movement flag. It stands only for "a new linguistic identity".
- **Footer:** "Part I · summary of slides 4, 7 and 10 · the qualified numbers are in the speaker notes". Its `section` is "Part I", which lights no footer entry, so the footer highlight runs Intro → RQ1 → RQ2 → RQ3 → Multilingual (Part II) without stepping back. The footer lists exactly those five sections.
- **Transition:** closes Part I. Last spoken line: "That closes Part I, paraphrasing. Part II takes the same ship through translation, and asks one more question: does what the text asserts survive?"

## Part II · Translation and truth (slides 14–23, Shushruth Vijay Kallutla)

- **Source:** pull request #2, commit `dbcae44` (his only open PR; rewritten as one commit on top of `a971bf8`), `presentation/journey-to-the-west.md` slides 2–11, imported into the deck from `pages/part2-translation.md` by one `src:` block in `slides.md`. His components (`components/degreezero/`), data (`data/degree_zero.json`, built by `scripts/build_degree_zero.py` from `Shushruth/results/`, 22 checks), images (`public/jttw/`) and research folder (`Shushruth/`) are byte-identical to his commit. His standalone deck still runs unchanged: `npm run dev:jttw`.
- **Not used:** his slide 1, the title card "The Journey to the West · Who writes the ship after the round trip?" with his name (standalone framing; its one spoken line repeats the Part I conclusion's handover). Restore it from `journey-to-the-west.md` if the team wants a Part II title card (0:15).
- **Changed for the combined deck (pathways kept separate):** four of his charts show the corpus paraphrases (ChatGPT ×1 etc.) as a reference next to the round trips. Those references are hidden with `:paraphrase-ref="false"` (a switch added to `DzDesign`, `DzIdentity`, `DzContradiction`, `DzAuthorTruth`; its default keeps his standalone deck as he built it), and the matching sentences are dropped from his notes. Everything else (layout, colours, animation, wording, sources) is his. Details per slide below.
- **Kept although it names ChatGPT:** on slide 18 the open-set column still lists "ChatGPT" as one of the candidate authors (his method, after Tripto et al.); it is a candidate class, not a paraphrase result.
- **Footer:** every Part II slide has `section: Multilingual`.

### 14 · The journey for truth
- **Time:** 0:40 (7:00) · **Clicks:** 3 (`v-click`)
- **Initially visible:** the Xuanzang scroll image; "Xuanzang 玄奘 · 602–664"; the translations he studied "contradicted each other"; his walk to India (629–645, 657 texts); "He spent his last 19 years translating them: checking every version against its source."
- **Clicks:** 1 the 1592 Shidetang edition (西遊記, "the quest to fetch the true scriptures"); 2 the Black Myth: Wukong cover ("still being retold 1,400 years later"); 3 "Xuanzang went west because the translations disagreed … *Is what returns still true?*"
- **Notes:** about 166 words (≈ 1:06 if read in full).

### 15 · Not "who is the author?" but "is it still true?"
- **Time:** 0:30 (7:30) · **Clicks:** 0
- **Visible:** Tripto et al.'s question in an ivory box ("Is the rewrite still traceable to its author?"), his own in a gold outline ("Is what the rewrite asserts contradicted by the original?"), and the Vedāntaparibhāṣā definition of valid testimony (Devanagari, IAST, translation).

### 16 · The ring and the tower
- **Time:** 0:35 (8:05) · **Clicks:** 3 · component `DzRingTower`
- **Clicks:** 1 the ring ("one meaning in every tongue"; Derrida quotation, p. 200); 2 the tower of filters up to the pivot language and the translator (Derrida quotation, pp. 165–166); 3 a text's path through the tower to T1, "the artefact", which carries signal (what is asserted, must be kept) and signature (style, may be let go).
- **Notes:** about 209 words (≈ 1:24).

### 17 · Two carpenters: translator and pivot
- **Time:** 0:30 (8:35) · **Clicks:** 2 · `DzDesign` (paraphrase reference hidden)
- **Clicks:** 1 T0 → S1 (Spanish or Chinese) → T1; 3,047 XSum texts by 7 authors; 2 the grid of Qwen3-4B, Gemma 3 4B, Phi-4-mini (whole text) and NLLB-600M (per sentence) × Spanish and Chinese, 3,047 round trips each, "8 cells · 24,376 round trips".
- **Changed:** the "Reference rewriters on the same texts: ChatGPT, PaLM2, Dipper, Pegasus paraphrases, ×1 to ×3" panel is hidden, and its notes sentence ("The corpus' own paraphrases of the same texts are the reference scale.") is dropped.

### 18 · The author fades, the translator signs
- **Time:** 0:55 (9:30) · **Clicks:** 3 · `DzIdentity` (paraphrase row hidden)
- **Clicks:** 1 BERT macro-F1 for the 7 authors (originals 0.68, chance 0.14): via Spanish 0.48 / 0.47 / 0.44 / 0.59, via Chinese 0.41 / 0.41 / 0.36 / 0.41; 2 who is named as the author (open set): the translator 31–59% against the original author 10–28%; 3 two donuts, "how much the text changes" (pivot 43%, translator 2.1%) and "which way style moves" (translator 52%, pivot 30%), and "translator κ 0.57 · pivot κ 0.58".
- **Changed:** the ChatGPT ×1 bar (0.21) is hidden, and "One ChatGPT paraphrase is worse than any round trip: 0.21." is dropped from the notes.

### 19 · Round trips change what a text asserts
- **Time:** 0:35 (10:05) · **Clicks:** 3 · `DzContradiction` (paraphrase row hidden)
- **Clicks:** 1 sentences contradicted by the original via Spanish: 7.1%, 7.5%, 9.2%, 11.6%; 2 via Chinese: 14.5%, 23.0%, 26.4%, 30.3%; 3 adds / omits / length per cell (NLLB-600M via Chinese omits 60%, length 74%).
- **Changed:** the ChatGPT ×1 "judge's floor" row (0.9%) is hidden and the rows close up; in the notes "The judge flags 0.9% of sentences in a ChatGPT paraphrase: that's its floor." and ", like ChatGPT" are dropped. Note: his notes say all translators add 4–8%; the slide shows NLLB-600M via Chinese adding 15.2%.

### 20 · Names carry the Chinese excess
- **Time:** 0:35 (10:40) · **Clicks:** 4 · `DzNames`
- **Clicks:** 1 fate of named sentences by pivot (kept 75% / 38%, substituted 7% / 36%, …); 2 of those, contradicted (substituted via Chinese 55%); 3 Derrida's double bind of the proper name (paraphrase) with the Lisa Walker and The Seagull examples; 4 "No name is purely proper" (paraphrase), with class-kept substitutions (Corbyn → Starmer, Spurs → Real Madrid, …).
- **Notes:** about 325 words (≈ 2:10), the longest script in the deck.

### 21 · Keeping the author is not keeping the truth
- **Time:** 0:35 (11:15) · **Clicks:** 3 · `DzAuthorTruth` (paraphrase point hidden)
- **Clicks:** 1 the eight cells, author signal kept against sentences contradicted; 2 the two counter-examples (NLLB via Spanish, Qwen via Chinese); 3 within-text correlations: author signal kept r = −0.04 (within Spanish −0.01, within Chinese 0.00), content deviation r = 0.51.
- **Changed:** the ChatGPT ×1 point is hidden (his notes do not mention it).

### 22 · Choosing without the original
- **Time:** 0:35 (11:50) · **Clicks:** 3 · `DzSteering`
- **Clicks:** 1 average translator, always Qwen, and the oracle per pivot; 2 the consensus pick (closes 49% of the gap from Qwen to the oracle in both pivots); 3 the e5 agreement pick and the AUCs (0.90 / 0.94 consensus vs 0.62 / 0.67 e5).

### 23 · Let the author go; keep what was said (Part II conclusion)
- **Time:** 0:30 (12:20) · **Clicks:** 0
- **Visible:** four findings (the author survives in part; two grammars, two jobs; truth is a separate axis; consensus steers), "The ring's promise survives as signal. The tower survives as signature.", and his limits line.
- **Last slide of the talk.** His own section conclusion, kept as submitted; the deck ends here (→ does nothing on this slide). His notes end without a closing "thank you".

---

## Archived supplementary slides

The 16 supplementary and appendix slides (Sam's methods, extra findings, S1–S3 with provenance, and the RQ3 supplementary slides) are not in the active deck. Their slide blocks, a table of what each was, restore instructions and their walkthrough sections are in `archive/supplementary/`. Their components and data are unchanged. The collective conclusion (former slide 24) is archived the same way in `archive/collective-conclusion/`.
