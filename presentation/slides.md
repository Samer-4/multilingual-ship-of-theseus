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
clicks: 5
section: RQ1
kicker: RQ1 · Measuring wording
heading: BLEU counts shared n-grams
badge: illustrative
source: 'Toy pair; computed in the component and checked against sacrebleu 2.5.1 (examples.json) · Papineni et al. 2002'
---

<BleuExplainer />

<!--
⏱ 0:25 · cumulative 1:25

[click] Tokenize both texts.
[click] Unigram precision: 6 of the 7 candidate words appear in the reference. (Clipping: a word only counts as often as it appears in the reference.)
[click] Same for 2-, 3- and 4-grams: longer phrases reward preserved word order. 3/6, 2/5, 1/4.
[click] Combine the four into one number: the geometric mean, 0.455. If any of the four were zero, BLEU would be zero.
[click] The candidate is shorter than the reference, 7 words against 8, so a brevity penalty of 0.867 stops short outputs from scoring well on precision alone. BLEU = 0.394, exactly what sacrebleu gives. In plain words: plenty of exact words and short phrases, few long ones.

BLEU only rewards exact surface overlap: it is our "wording" measure.
Backup detail: geometric mean = exp(¼ Σ log pₙ); BP = min(1, e^(1 − r/c)).
-->

---
clicks: 5
section: RQ1
kicker: RQ1 · Measuring meaning
heading: BERTScore matches tokens by meaning, not spelling
badge: actual
source: 'Real roberta-large layer-17 cosines incl. the ⟨s⟩ ⟨/s⟩ markers (bert_score 0.3.12, no idf); P, R, F1 identical to bert_score.score · scripts/build_examples.py · Zhang et al. 2020'
---

<BertScoreExplainer />

<!--
⏱ 0:30 · cumulative 1:55

[click] Every token becomes a contextual vector from RoBERTa-large, layer 17. Similar meanings point in similar directions. (The barcodes are schematic.)
[click] Compare every candidate token with every reference token by cosine similarity. These are the real values; vessel against ship is 0.95.
[click] Precision: each candidate word keeps its best match and we average: 0.937.
[click] Recall: each reference word keeps its best match: 0.943. The thin strips are the sentence start and end markers. bert_score never scores them, but a word may match them, and here "the" does.
[click] F1 = 0.940, identical to the bert_score library. Rescaled against the typical score of unrelated text, as in the research: 0.645. No word is shared, yet the pair is 64% of the way from unrelated to identical: different words, same meaning.

Why the markers matter: computed over word tokens only, recall would be 0.932 and F1 0.934. Including the markers, as bert_score does, reproduces its output exactly; the slide shows the library's computation.
-->

---
clicks: 6
section: RQ1
kicker: RQ1 · Measuring style
heading: Style is a vector of habits, compared with T0
badge: mixed
source: 'A: spaCy en_core_web_sm parse of a toy sentence (examples.json) · B, C: ChatGPT T3 means, Sam/results/sot_analysis/style_components_T3.csv · docs/metric_standard.md'
---

<StyleExplainer />

<!--
⏱ 0:30 · cumulative 2:25

Style is how something is written rather than what it says. We read it off a parse.
[click] Part-of-speech tags from spaCy.
[click] The dependency parse: who modifies whom.
[click] Punctuation, function words and character n-grams.
[click] Stage A, the features: each family becomes a list of rates. This is one toy sentence; RQ1 does it for every whole text.
[click] Stage B, the comparison: for each pair of texts we compare T0's features with T3's using 11 measures (cosines, Jensen–Shannon, L1, Burrows' Delta) and put each one on the retained scale: 0 is as different as an unrelated text, 1 is the same as T0. These dots are the real ChatGPT T3 averages.
[click] Stage C, the aggregation: average within each family, then across the five families: 0.454. Punctuation is the most fragile family.

Only stage A uses the toy sentence; B and C are actual results. Everything fitted (z-score means and SDs, word lists, n-gram vocabulary) uses held-out reference texts, never the analysed texts.
-->

---
clicks: 2
section: RQ1
kicker: RQ1 · One scale for every metric
heading: Normalize to "identical" and "unrelated"
badge: actual
source: 'Floors: Sam/results/sot_analysis/floors_by_dataset.csv (XSum) · formula: pilot.metrics.retained, docs/metric_standard.md'
---

<NormalizationScale />

<!--
⏱ 0:10 · cumulative 2:35

Raw metrics live on different scales. [click] We anchor each one: identical text = 1, an unrelated original from the same dataset = 0. The distance metric flips direction.
[click] The gold values were carried along: BERTScore 0.55 becomes 0.62 retained, 62% of the way from unrelated to identical. Similarities: (s − floor)/(1 − floor). Distances: (floor − d)/floor.
-->

---
clicks: 3
section: RQ1
kicker: RQ1 · Results
heading: Wording and style decay; meaning is more resilient
badge: actual
source: 'Sam/results/sot_analysis/decay_curves.csv, style_vs_content.csv · 16,682 originals, 2,996 articles, 7 datasets · 95% article bootstrap CIs'
---

<DecayCurves />

<!--
⏱ 0:25 · cumulative 3:00

All seven datasets, on the retained scale.
[click] Round 1 does most of the damage: 71–90% of the T3 loss is already there at T1.
[click] T2 and T3. Exact wording collapses: BLEU ends at 0.07–0.31. Style fades too, to 0.36–0.57. BERTScore stays highest, but only just.
[click] Put the T3 endpoints on one axis and add MPNet, a sentence-embedding view of meaning: 0.68–0.86. So the order is wording < style < meaning for every paraphraser, but be careful with the size. With BERTScore the lead over style is small, +0.01 for Dipper to +0.10 for ChatGPT (every CI excludes zero); with MPNet it is large. How much meaning survives depends on the metric and on the paraphraser: Dipper changes the most on every metric; PaLM keeps the most wording and style, ChatGPT the most MPNet meaning. ChatGPT keeps the meaning but rewrites in its own voice, which is our bridge to RQ2 and RQ3.
-->

---
clicks: 5
section: RQ2
kicker: RQ2 · Who wrote the original?
heading: From text to features
badge: illustrative
source: 'Representations as in pilot.attribution.make_model · toy TF-IDF corpus (sklearn formula) · 187-feature composition from the real column list'
---

<FeatureMatrixBuild />

<!--
⏱ 0:25 · cumulative 3:25

RQ2: can a classifier trained on originals still name the original source (Human or one of six LLMs) after paraphrasing?
[click] Character n-grams, 2 to 5 characters inside word boundaries: they capture spelling, morphology and punctuation habits.
[click] Word unigrams and bigrams.
[click] TF-IDF, intuition first: count each word in each text; note how many texts use it; then weigh. "the" and "ship" appear everywhere and weigh little; "new" or "and" appear once and weigh most. The formula just says that: log-damped count times rarity.
[click] Plus 187 stylometric rates from spaCy: surface, punctuation, 100 function words, POS tags, dependency labels.
[click] Four separate representations, each with its own logistic regression. Character n-grams is our headline model; length-only is a control.
-->

---
clicks: 4
section: RQ2
kicker: RQ2 · Protocol
heading: Train on originals, test on unseen articles
badge: illustrative
source: 'docs/protocol_rq2.md · port of Samer Ahmed''s protocol (pilot.attribution), 100% identical T0 predictions'
---

<ClassifierPipeline />

<!--
⏱ 0:25 · cumulative 3:50

Each column is an article; T0 holds its seven source versions, T1–T3 the four paraphrasers' rewrites.
[click] We split by article: a held-out article takes every one of its texts to the test side, so the classifier never matches a rewrite to content it trained on.
[click] Training uses T0 originals only: it never sees a paraphrase. It learns one weight per feature for each source.
[click] Then it scores the held-out originals and each paraphraser's T1, T2 and T3: seven probabilities, and the highest is the prediction. That is all the softmax formula says.
[click] Repeat for every fold and five shufflings, 25 splits, with separate classifiers per dataset; macro-F1 over 7 sources, chance 0.143.
-->

---
clicks: 4
section: RQ2
kicker: RQ2 · Evaluation
heading: Precision, recall, F1 and macro-F1
badge: mixed
source: 'Toy 3-class example computed in the component · real matrix: Samer/results/rq2/confusion_counts.csv (char n-grams, T0)'
---

<ConfusionExplainer />

<!--
⏱ 0:30 · cumulative 4:20

[click] Twelve test texts drop into true-by-predicted cells. Gold dots are correct.
[click] Precision for Human: of the texts we called Human, how many were? 4/6. Recall: of the truly Human texts, how many did we find? 4/5.
[click] F1 is their harmonic mean; macro-F1 averages F1 over classes, so a rare class counts as much as a common one. Here 0.68.
[click] The real task has seven sources. On XSum originals the classifier gets the diagonal right far more often than chance: macro-F1 0.43 vs 0.14. (Full corpus, with ~2,000 training originals per dataset: 0.70.)
-->

---
clicks: 4
section: RQ2
kicker: RQ2 · Results
heading: Paraphrasing erases the source
badge: actual
source: 'Sam/results/rq2_attribution/full_scores.csv, full_rewriter_takeover.csv · 7 datasets pooled · char 2–5-grams · shared opening removed · 95% article bootstrap CIs'
---

<AttributionCurves />

<!--
⏱ 0:40 · cumulative 5:00

All seven datasets, 16,682 originals. Originals are identified at macro-F1 0.70.
[click] After paraphrasing: Pegasus 0.46, PaLM 0.37, Dipper 0.30, ChatGPT 0.26 at T3. Round 1 does most of it, but the decline continues to T3 for every paraphraser.
[click] Dotted lines: a classifier that only sees length. For Dipper, the text model is no better than length alone at T3: what survives is mostly length.
[click] And ChatGPT does something different. 55% of its rewrites of non-OpenAI texts are attributed to OpenAI, against 4% of the originals, in every dataset (33–74%). The classifier is not just losing the source.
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
⏱ 0:20 · cumulative 5:20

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
source: 'The 60 synthetic documents of slide 13 · standardisation, correlation matrix, eigenvectors, variances and projections computed exactly in the component (utils/geom3d.ts)'
---

<Pca3D />

<!--
⏱ 0:35 · cumulative 5:55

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
⏱ 0:30 · cumulative 6:25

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
⏱ 0:35 · cumulative 7:00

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
⏱ 0:30 · cumulative 7:30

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
⏱ 0:30 · cumulative 8:00

[click] Condition 1, the reference: train and test in English.
[click] Condition 2, zero-shot: train in English, test on translations. Does the authorship signal survive translation without retraining?
[click] Condition 3: train and test in the target language. If 3 recovers what 2 lost, the signal is still there but expressed differently; if neither does, translation erased it.
[click] The slots are empty on purpose: this is a design, not a finding.
-->

---
clicks: 4
section: Conclusion
bare: true
source: 'Summary of slides 8, 12 and 16 · the qualified numbers are in the speaker notes'
---

<ShipScene mode="finale" />

<!--
⏱ 1:00 · cumulative 9:00 (+1:00 buffer = 10:00)

Back to the ship. Every plank has been replaced.
[click] Meaning survives. After three paraphrases, sentence-embedding similarity (MPNet) still keeps 0.68–0.86 of the way from an unrelated text to the original, while exact wording (BLEU) keeps 0.07–0.31. BERTScore sits only slightly above style (+0.01 to +0.10), so "meaning" here means the overall content, not the exact phrasing.
[click] Original style fades. Style retention falls to 0.36–0.57, and a classifier that names the source of an original at macro-F1 0.70 drops to 0.26–0.46 after three rounds. For ChatGPT, 55% of rewrites are attributed to OpenAI.
[click] New fingerprints emerge. The paraphraser itself can be identified, around 0.67–0.73 macro-F1 against chance 0.25, rising with every round. This is the matched XSum cohort of 178 documents; part of the signal is length alone.
[click] So: a document can preserve what it says while losing the identity of who said it.

Thank you. Supplementary slides follow for questions.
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
kicker: Supplementary · translation vs paraphrase
heading: Round-trip translation keeps more
badge: actual
source: 'Sam/results/sot_analysis/translation_vs_paraphrase_T3_gap.csv · Sam/results/rq2_attribution/family_gap_T3.csv · 178 XSum originals'
---

<FamilyGapChart />

<!--
Supplementary. On the same 178 XSum originals, EN→ES→EN translation preserves more on every RQ1 metric and keeps more of the source signal (RQ2). Narrow comparison: one dataset, one language pair, 31 articles.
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
