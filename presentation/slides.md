---
theme: default
title: The Ship of Theseus — what remains of a text after it is rewritten?
info: |
  CS 6120 (Northeastern) research presentation: Multilingual Ship of Theseus.
  Sam Wong · Samer Ahmed. Results are read from data/results.json (see README).
author: Sam Wong, Samer Ahmed
favicon: /favicon.svg
colorSchema: dark
canvasWidth: 1280
aspectRatio: 16/9
defaults:
  layout: stage
layout: stage
transition: fade
fonts:
  provider: none
  sans: Inter Variable
  serif: Source Serif 4 Variable
  mono: JetBrains Mono Variable
drawings:
  persist: false
duration: 10min
timer: countdown
clicks: 4
bare: true
section: Intro
source: 'Original illustration'
---

<ShipScene mode="intro" />

<!--
⏱ 0:20 · cumulative 0:20

The Athenians kept Theseus's ship for centuries, replacing each rotten plank with new timber. [click] One round of repairs. [click] Two. [click] Three: no original plank remains. [click] Is it still the same ship?

That's the question of this talk, asked about text instead of timber.
-->

---
clicks: 4
section: Intro
kicker: From ships to documents
heading: What if the ship were a document?
badge: actual
source: 'Ship of Theseus corpus (Tripto et al.), sci_gen_paraphrased.csv · chain chosen by scripts/find_chain_example.py · retention checked with pilot.metrics.lexical_scores'
---

<ShipToText />

<!--
⏱ 0:20 · cumulative 0:40

[click] The planks become lines of text. This is a real sentence from the corpus, the original, T0. Its eight content words are our original planks.
[click] ChatGPT paraphrases it once: T1. Six of the eight are still there; "improves" became "improved", which counts as a new plank.
[click] Paraphrase the paraphrase: T2. Five of eight.
[click] And again: T3. Four of eight, yet it still says the same thing: additive manufacturing has advanced tissue engineering over the past ten years.

Ivory = an original content word still present; green = a new content word; grey = stop words, which the metric ignores. Right column: content-word retention against T0, the exact research definition (verified with pilot.metrics.lexical_scores).
Q&A: first sentence only; the full texts are longer. Chosen from 1,026 real chains whose retention falls at every round (data/chain_candidates.json); this one matches 8 → 6 → 5 → 4 with MPNet similarity to T0 ≥ 0.95 at every round.
-->

---
clicks: 4
section: Intro
kicker: Experimental scale
heading: 7 datasets · 7 sources · 4 paraphrasers · 3 rounds
badge: actual
source: 'Sam/results/rq2_attribution/full_scores.csv (per-dataset counts) · Sam/results/sot_analysis/decay_curves.csv · Sam/RQ1_SOT_Results.md'
---

<ScaleTree />

<!--
⏱ 0:20 · cumulative 1:00

[click] Seven datasets from the Ship of Theseus corpus: Reddit CMV, ELI5, scientific writing, TL;DR, WritingPrompts, XSum news, Yelp reviews.
[click] Each article exists in up to seven versions: one human and six LLMs (BigScience, Eleuther, LLaMA, OpenAI, PaLM, Tsinghua). These are the "original sources" for RQ2.
[click] Each original was paraphrased three times in a row by four paraphrasers: ChatGPT, PaLM, Dipper, Pegasus.
[click] We keep only originals that every paraphraser completed to T3: 16,682 originals from 2,996 articles; 200k rewrites; 583,870 scored pairs.

Q&A: the statistical unit is the article; every CI resamples articles.
-->

---
clicks: 3
section: RQ1
kicker: RQ1 · Results
heading: Wording goes first; meaning lasts longest
badge: actual
source: 'Sam/results/sot_analysis/decay_curves.csv, style_vs_content.csv, convergence_round1_share.csv, floors_by_dataset.csv · 16,682 originals, 2,996 articles, 7 datasets · 95% article bootstrap CIs'
---

<DecayCurves />

<!--
⏱ 0:30 · cumulative 1:30

All seven datasets. Every metric is rescaled so that 1 means identical to the original and 0 means as different as an unrelated original from the same dataset.
[click] Round 1 does most of the damage: 74–85% of the BERTScore loss at T3 is already there at T1.
[click] By T3 exact wording collapses (BLEU 0.07–0.31) and style fades (0.36–0.57). Meaning lasts longest, but how much depends on the metric: BERTScore stays only just above style, while MPNet, a sentence-embedding view of meaning, keeps 0.68–0.86.
[click] BERTScore leads style by only +0.01 (Dipper) to +0.10 (ChatGPT), though every CI excludes zero. Dipper changes the most on every metric; PaLM keeps the most wording and style.

Backup: retained = (s − floor)/(1 − floor) for similarities, (floor − d)/floor for distances; floor = per-dataset mean over 200 unrelated T0 pairs (median for word edit rate). Round-1 share of the T3 loss is 71–90% for chrF. PaLM also keeps the most BERTScore meaning (0.62); ChatGPT's MPNet lead over PaLM is narrow (0.865 vs 0.854).
-->

---
clicks: 2
section: RQ1
kicker: RQ1 · Results
heading: Punctuation goes first; names and numbers thin out
badge: actual
source: 'Sam/results/sot_analysis/style_blocks_T3.csv, decay_curves.csv (entity, number recall, sentence coverage), information_curves.csv · 16,682 originals, 7 datasets'
---

<WhatGetsLost />

<!--
⏱ 0:25 · cumulative 1:55

Which parts of a text go first?
[click] Style, family by family. Punctuation is the most fragile family for every paraphraser: only 0.18 (Dipper) to 0.39 (PaLM) of the original punctuation habits survive. Syntax and character n-grams hold best.
[click] Facts. ChatGPT keeps the most: 81% of named entities and 65% of numbers. Dipper keeps 38% of names and 14% of numbers. Pegasus covers the most original sentences but drops the names inside them. 75–97% of T3 rewrites trigger at least one content warning; these are heuristic flags, not confirmed errors.

Backup: a paraphrased name counts as a loss (e.g. "the US" for "the United States"). By source, texts written by Eleuther-AI lose the most style (Dipper keeps 0.08); OpenAI and LLaMA texts keep the most.
-->

---
clicks: 2
section: RQ1
kicker: RQ1 · Results
heading: How hard you paraphrase matters
badge: actual
source: 'Sam/results/sot_analysis/decay_curves.csv (intensity settings), convergence_steps.csv · 16,682 originals, 7 datasets'
---

<IntensityMatters />

<!--
⏱ 0:25 · cumulative 2:20

The corpus also has lighter and heavier settings of Pegasus and Dipper.
[click] A light Pegasus paraphrase keeps 0.64 of the wording and 0.80 of the style. Dipper's strongest setting ends below zero on every metric: after three rounds it is no closer to the original than an unrelated text.
[click] And the paraphrasers settle differently. ChatGPT, PaLM and Pegasus change less every round (PaLM 53% → 19% of words), and about 2.5% of PaLM and Pegasus T3 outputs are identical to their input. Dipper keeps rewriting 83–88% of the words every round. ChatGPT keeps meaning but rewrites in its own voice, which is our bridge to RQ2.
-->

---
clicks: 3
section: RQ2
kicker: RQ2 · Who wrote the original?
heading: Four classifiers guess the source
badge: actual
source: 'One real eli5 item (eli5-16773, Human) and its ChatGPT T3 rewrite · features: pilot.attribution · predictions: rq2_full.py, opening removed, vote over 5 repeats · presentation/scripts/build_rq2_example.py'
---

<FourClassifiers />

<!--
⏱ 0:25 · cumulative 2:45

RQ2: can a classifier trained on originals still name the original source, Human or one of six LLMs, after paraphrasing? We use four classifiers, each a logistic regression on a different view of the text, trained on originals only and tested on articles it never saw (5 folds × 5 repeats, a separate classifier per dataset). Here is one real answer from ELI5, written by a human. The grey words are the opening that every version of this article shares, so we remove it first.
[click] Character n-grams, our headline model, read small pieces of words like "its" without the apostrophe. Word n-grams read words and word pairs. The style model reads 187 rates such as words per sentence and commas per token. The length-only control reads just four numbers about length.
[click] On the original, the three text classifiers all say Human, correctly. Length alone guesses PaLM.
[click] Now the same answer after three ChatGPT rewrites. Longer sentences, longer words, "nevertheless", "feasible". All four classifiers now say OpenAI. That's RQ2 in one example.

Backup: an illustrative pick: on the original, the three text models are right and length-only wrong in all 5 repeats; on the T3 rewrite the char model says OpenAI in all 5. The n-grams shown occur in the text but are examples, not the model's top weights.
-->

---
clicks: 2
section: RQ2
kicker: RQ2 · Results
heading: Paraphrasing weakens the source signal
badge: actual
source: 'Sam/results/rq2_attribution/full_scores.csv, full_retained_by_dataset.csv · 7 datasets pooled · char 2–5-grams · shared opening removed · 95% article bootstrap CIs'
---

<AttributionCurves />

<!--
⏱ 0:30 · cumulative 3:15

All seven datasets, 16,682 originals. The score is macro-F1: the F1 averaged over the seven sources, so every source counts equally; chance is 0.14. Every LLM text starts with the first ~30 words of the human article, so we remove that shared opening from every text. Originals are identified at macro-F1 0.70.
[click] After paraphrasing: Pegasus 0.46, PaLM 0.37, Dipper 0.30, ChatGPT 0.26 at T3. Round 1 does most of it, but the decline continues to T3 for every paraphraser.
[click] As a share of the originals' lead over chance: Pegasus keeps 56% of the source signal, PaLM 41%, Dipper 28%, ChatGPT 21%. Pegasus keeps the most in every dataset; ChatGPT the least in six of seven (only 8% in eli5).

Backup: removing the shared opening leaves T0 scores the same or higher, so the opening carries content, not the source signal. The word n-gram and style-feature classifiers give the same ranking.
-->

---
clicks: 3
section: RQ2
kicker: RQ2 · Results
heading: The leftover source signal is mostly text length
badge: actual
source: 'Sam/results/rq2_attribution/full_scores.csv (opening_removed: tfidf_char, length_only; truncated_50: tfidf_char) · 7 datasets pooled'
---

<MostlyLength />

<!--
⏱ 0:25 · cumulative 3:40

After three paraphrases the classifier can still name the source better than chance. How much of that comes from writing style, and how much just from how long the text is?
[click] The character n-gram classifier on the full texts, as on the previous slide.
[click] A classifier that sees only length (dashed) gets most of the way. For Dipper, the text adds nothing at T3: gain 0.00.
[click] Cut every text to its first 50 words, so length can't help: ChatGPT, PaLM and Dipper fall to 0.16–0.22, near chance 0.14. Only Pegasus keeps a clear signal (0.34).

Backup: truncation doesn't remove length completely (some texts are shorter than 50 words, sentence statistics remain), so cut originals still reach 0.50 and length-only gets 0.30 on them. The style-feature classifier on Dipper is worse than length alone at every round (−0.09 to −0.10).
-->

---
clicks: 4
section: RQ2
kicker: RQ2 · Results
heading: ChatGPT relabels its input as its own family
badge: actual
source: 'Sam/results/rq2_attribution/full_rewriter_takeover.csv · T3 · char n-grams · shared opening removed'
---

<ChatGPTRelabels />

<!--
⏱ 0:30 · cumulative 4:10

The classifier isn't only losing the source. Look at where ChatGPT's rewrites go.
[click] Among texts whose true source is not OpenAI, the originals are attributed to OpenAI 1–10% of the time (4% overall).
[click] After three ChatGPT rewrites: 55%, and in every dataset, from 33% (yelp) to 74% (eli5). ChatGPT's low attribution score is largely a systematic relabelling toward its own family.
[click] Is this general? PaLM is also a source class. PaLM rewrites are attributed to PaLM 16% of the time, against 5% for originals, but Dipper's rewrites even more often (19%). So there is no PaLM-specific takeover.
[click] So: what if the original identity is not simply disappearing, but being replaced?
-->
---
clicks: 5
section: RQ3
kicker: RQ3 · Paraphraser fingerprints
heading: Every document is a point in feature space
badge: mixed
source: 'Steps 0–4: 60 synthetic documents, 3 features (data/illustrative_cloud.ts) · step 5: one real standardised row and the cohort size from data/pca_rq3.json (scripts/compute_pca.py)'
---

<FeatureSpace3D />

<!--
⏱ 0:20 · cumulative 4:30

RQ3 flips the question: given a rewrite, which paraphraser produced it? To answer it we describe each text by numbers.
[click] One feature, average sentence length: the document is a position on a line.
[click] Add punctuation per 100 words: now it's a point in a plane.
[click] Add nouns per 100 words: a point in 3-D space. Each feature is one dimension.
[click] Do that for many documents and you get a cloud; similar writing sits close together. (These 60 documents are synthetic, for illustration.)
[click] Our real rewrites have 187 features each, so each one is a point in 187 dimensions. That strip is one real ChatGPT rewrite. We can't draw 187 axes, so we need a principled way to look at the cloud in two.
-->

---
clicks: 6
section: RQ3
kicker: RQ3 · A lens, not the classifier
heading: How PCA flattens a cloud
badge: illustrative
source: 'The 60 synthetic documents of slide 11 · standardisation, correlation matrix, eigenvectors, variances and projections computed exactly in the component (utils/geom3d.ts)'
---

<Pca3D />

<!--
⏱ 0:35 · cumulative 5:05

Same 60 synthetic documents as before.
[click] First, centre the cloud on its mean and put every feature in standard-deviation units, so no feature dominates because of its unit.
[click] Now take a line through the centre and drop every point's shadow onto it. Turn the line: the shadows spread out more or less. The direction where they spread the most, the most variance, is the first principal component. Here it captures 67%.
[click] The second component is the best direction perpendicular to the first: 26%.
[click] These two directions span a plane. Drop every point onto it.
[click] And turn to face that plane. This is an ordinary 2-D PCA plot: three dimensions became two, and we kept 92% of the variance.
[click] In symbols: the directions are the top eigenvectors of the covariance matrix. Two things to remember: PCA finds the directions along which the data varies most, and it never sees any labels. It is a lens for looking, not our classifier.
-->

---
clicks: 4
section: RQ3
kicker: RQ3 · The real feature space
heading: PCA on our rewrites
badge: exploratory
source: 'PCA scores from presentation/data/pca_rq3.json (scripts/compute_pca.py): 187 features, 2,136 rewrites, 178 documents, 31 articles · fitted once, no labels · exploratory, not a research result'
---

<PcaFingerprints />

<!--
⏱ 0:30 · cumulative 5:35

Now the real data: 2,136 rewrites from the matched XSum cohort, 187 features each, PCA fitted once on all of them, without labels. The first two components hold under 10% of the variance.
[click] Colour each rewrite by its paraphraser, after the fit. They overlap heavily: in an ordinary PCA you can't see the fingerprints.
[click] Why? Look at one document: its 12 rewrites (four paraphrasers, three rounds) sit together. What a text is about moves its style features more than who rewrote it.
[click] So subtract each document's own average over its 12 rewrites. No paraphraser label is used. On the same axes, this is an exact shift, and the cloud contracts.
[click] Refit PCA on the centred features, and the paraphrasers' centres move apart. This is an exploratory picture for this talk, not part of the experiment, and it proves nothing on its own: two components keep about 10% of the variance. The test is the classifier on all 187 features, next.

Q&A: the centring uses every rewrite of a document, so it is not something a classifier could do on a single unseen text; that is another reason this is only a visualisation.
-->

---
clicks: 4
section: RQ3
kicker: RQ3 · Results (matched XSum cohort)
heading: The rewriter leaves its own signature
badge: actual
source: 'Sam/results/rq3_fingerprint/scores_main.csv, scores_cross_round.csv, per_class.csv, family_difference.csv · matched XSum: 178 documents, 31 articles'
---

<FingerprintResults />

<!--
⏱ 0:35 · cumulative 6:10

Note the scope: this is the matched XSum cohort, 178 documents, not the full corpus of RQ1 and RQ2. Chance is 0.25.
[click] Every model identifies the paraphraser well above chance, and every model improves round by round: stylometric 0.67 → 0.70 → 0.73. Adjacent-round CIs overlap: 31 articles.
[click] Length alone already reaches 0.51–0.57, so part of the fingerprint is how long the rewrite is; style features add about +0.16 on top.
[click] Train on T1, test on T3: 0.71, higher than testing on T1 itself (0.65). The fingerprint doesn't change kind across rounds; it gets stronger.
[click] ChatGPT, Pegasus and Dipper are easy to spot; PaLM is hardest (0.55). Paraphrasers leave a stronger stylometric fingerprint than round-trip translators (+0.21, chance-corrected).
-->

---
clicks: 4
section: Multilingual
kicker: Proposed extension
heading: Can linguistic identity cross languages?
badge: proposed
source: 'Design only: presentation/data/manual/multilingual_extension.json · no forward-translation experiment has been run'
---

<CrossLingualFlow />

<!--
⏱ 0:30 · cumulative 6:40

Everything so far stayed in English. The next step we propose:
[click] Take English documents with known authorship, Human or AI.
[click] Machine-translate them forward into several languages. Each translation keeps its original label. (Spanish matches our round-trip work; the other languages are placeholders.)
[click] Two kinds of identity now coexist: who wrote the original, which we want to detect, and which system translated it. RQ3 tells us translators leave fingerprints too, so that's a confound we must control.
[click] This is separate from the completed round-trip experiments, which translate back to English and compare against the original.
-->

---
clicks: 4
section: Multilingual
kicker: Proposed extension · design
heading: Three ways to test cross-lingual detection
badge: proposed
source: 'Design only · results slots read from data/manual/multilingual_extension.json (all null) · fill them and re-run build_data.py'
---

<CrossLingualDesign />

<!--
⏱ 0:30 · cumulative 7:10

[click] Condition 1, the reference: train and test in English.
[click] Condition 2, zero-shot: train in English, test on translations. Does the authorship signal survive translation without retraining?
[click] Condition 3: train and test in the target language. If 3 recovers what 2 lost, the signal is still there but expressed differently; if neither does, translation erased it.
[click] The slots are empty on purpose: this is a design, not a finding.
-->

---
clicks: 4
section: Conclusion
bare: true
source: 'Summary of slides 4, 8 and 14 · the qualified numbers are in the speaker notes'
---

<ShipScene mode="finale" />

<!--
⏱ 1:00 · cumulative 8:10 (+1:50 buffer = 10:00)

Back to the ship. Every plank has been replaced.
[click] Meaning survives. After three paraphrases, sentence-embedding similarity (MPNet) still keeps 0.68–0.86 of the way from an unrelated text to the original, while exact wording (BLEU) keeps 0.07–0.31. BERTScore sits only slightly above style (+0.01 to +0.10), so "meaning" here means the overall content, not the exact phrasing.
[click] Original style fades. Style retention falls to 0.36–0.57, and a classifier that names the source of an original at macro-F1 0.70 drops to 0.26–0.46 after three rounds. For ChatGPT, 55% of rewrites are attributed to OpenAI.
[click] New fingerprints emerge. The paraphraser itself can be identified, around 0.67–0.73 macro-F1 against chance 0.25, rising with every round. This is the matched XSum cohort of 178 documents; part of the signal is length alone.
[click] So: a document can preserve what it says while losing the identity of who said it.

Thank you. Supplementary slides follow for questions.
-->

---
clicks: 4
section: Appendix
kicker: Supplementary · RQ1 method · Measuring wording and meaning
heading: BLEU counts shared words; BERTScore matches meaning
badge: illustrative
source: 'Toy pairs · BLEU checked against sacrebleu 2.5.1 · BERTScore: real roberta-large layer-17 cosines, score from bert_score 0.3.12 (scripts/build_examples.py) · Papineni et al. 2002; Zhang et al. 2020'
---

<WordingMeaning />

<!--
Supplementary (method). [click] BLEU, our wording measure: which words and short phrases of the rewrite also appear in the original? Six of seven single words, but only one of four 4-word phrases.
[click] Combined, BLEU 0.39: plenty of shared words, few shared long phrases. It only rewards exact surface overlap.
[click] BERTScore, our meaning measure. This rewrite shares no word with the original. RoBERTa turns every token into a contextual vector, and we compare every word with every word: vessel against ship is 0.95.
[click] Each word keeps its best match, and the matches are averaged: BERTScore 0.64. No word in common, yet close in meaning.

Backup: BLEU = brevity penalty × geometric mean of the clipped 1–4-gram precisions (0.867 × 0.455 = 0.394, same as sacrebleu). BERTScore: precision = mean over candidate words of their best cosine, recall the same over reference words, F1 = 0.940, identical to bert_score; rescaled with bert_score's baseline b = 0.831 → 0.645. The research then puts this on the retained scale (next slides).
-->

---
clicks: 3
section: Appendix
kicker: Supplementary · RQ1 method · Measuring style
heading: Style is how something is written
badge: mixed
source: 'Toy sentence: spaCy en_core_web_sm parse (examples.json) · ChatGPT T3: Sam/results/sot_analysis/style_components_T3.csv · docs/metric_standard.md'
---

<StyleExplainer />

<!--
Supplementary (method). [click] We read style off a parse: parts of speech, punctuation, function words and character n-grams, plus sentence and word length. Measured on every whole text.
[click] For each rewrite we compare these habits with the original's, family by family. Real result for ChatGPT after three rounds: punctuation is the most fragile family.
[click] The style score is the mean of the five families: 0.45. ChatGPT keeps under half of the original style.

Backup: 11 comparison measures (z-scored cosines, Jensen–Shannon, L1, Burrows' Delta), each on the retained scale, averaged within each family first so overlapping measures don't count twice. Everything fitted (z-score means and SDs, word lists, n-gram vocabulary) uses held-out reference texts.
-->

---
clicks: 4
section: Appendix
kicker: Supplementary · RQ2 method · Protocol and score
heading: Train on originals, test on unseen articles
badge: mixed
source: 'docs/protocol_rq2.md · port of Samer Ahmed''s protocol (pilot.attribution) · matrix: Sam/results/rq2_attribution/full_confusion.csv (char n-grams, T0, shared opening removed, 7 datasets × 5 repeats pooled)'
---

<ClassifierPipeline />

<!--
Supplementary (method). How we test it. Each column is an article: T0 holds its seven source versions, T1–T3 the four paraphrasers' rewrites.
[click] We split by article, so the classifier never meets a rewrite of something it trained on.
[click] It trains on the originals only. It never sees a paraphrase.
[click] Then it predicts the source of the held-out originals and of every paraphrase round. Five folds, five repeats, a separate classifier for each dataset.
[click] On the originals it gets the diagonal right far more often than chance: macro-F1 0.70 against 0.14. Macro-F1 averages the F1 of the seven sources, so every source counts equally. LLaMA, Tsinghua and Human are confused with each other most.

Backup: C = 10 for TF-IDF and 1 for stylometric, balanced class weights, never tuned; seed 6120. 16,682 originals × 5 repeats = 83,410 predictions in the matrix.
-->

---
clicks: 1
section: Appendix
kicker: Supplementary · RQ1
heading: Every metric at T3
badge: actual
source: 'Sam/results/sot_analysis/decay_curves.csv · all 7 datasets · retained scale · information metrics are heuristic warnings'
---

<MetricStrip />

<!--
Supplementary. Meaning metrics (MPNet, E5) compress differences; BERTScore and lexical metrics separate paraphrasers more. Entity/number recall are heuristics: a paraphrased name counts as a loss.
-->

---
clicks: 1
section: Appendix
kicker: Supplementary · RQ2 by dataset
heading: Retained attribution at T3, per dataset
badge: actual
source: 'Sam/results/rq2_attribution/full_retained_by_dataset.csv · char n-grams · shared opening removed'
---

<RetainedHeatmap />

<!--
Supplementary. The ranking holds in every dataset: Pegasus retains the most; ChatGPT the least in six of seven (essentially nothing in eli5).
-->

---
section: Appendix
kicker: Supplementary · provenance
heading: Where every number comes from
badge: actual
source: 'presentation/data/results.json (_meta) · regenerate with npm run data'
---

<Provenance />

<!--
Supplementary. Every results slide reads presentation/data/results.json, built from the committed CSVs by scripts/build_data.py, which also runs the consistency checks listed here.
-->
