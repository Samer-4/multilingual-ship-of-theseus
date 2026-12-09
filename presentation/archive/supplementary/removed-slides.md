<!--
Archived supplementary and appendix slides (removed from the active deck on 2026-12-08 when the complete team talk
was assembled). The 16 blocks below are verbatim from slides.md, in their former order (slides 15-30 of the two-part
deck): Sam's method slides, extra findings, S1-S3 (incl. provenance), then the RQ3 supplementary slides. Each block
starts with its separator line; paste blocks back after the last active slide to restore them. Their components are
unchanged in components/ (see README.md here). Not read by Slidev.
-->

---
clicks: 4
section: Appendix
kicker: Supplementary · RQ1 method · Measuring wording and meaning
heading: BLEU counts shared words; BERTScore matches meaning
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
clicks: 2
section: Appendix
kicker: Supplementary · RQ1 · Results
heading: How hard you paraphrase matters
source: 'Sam/results/sot_analysis/decay_curves.csv (intensity settings), convergence_steps.csv · 16,682 originals, 7 datasets'
---

<IntensityMatters />

<!--
Supplementary. The corpus also has lighter and heavier settings of Pegasus and Dipper.
[click] A light Pegasus paraphrase keeps 0.64 of the wording and 0.80 of the style. Dipper's strongest setting ends below zero on every metric: after three rounds it is no closer to the original than an unrelated text.
[click] And the paraphrasers settle differently. ChatGPT, PaLM and Pegasus change less every round (PaLM 53% → 19% of words), and about 2.5% of PaLM and Pegasus T3 outputs are identical to their input. Dipper keeps rewriting 83–88% of the words every round.
-->

---
clicks: 3
section: Appendix
kicker: Supplementary · RQ2 · Results
heading: The leftover source signal is mostly text length
source: 'Sam/results/rq2_attribution/full_scores.csv (opening_removed: tfidf_char, length_only; truncated_50: tfidf_char) · 7 datasets pooled'
---

<MostlyLength />

<!--
Supplementary. After three paraphrases the classifier can still name the source better than chance. How much of that comes from writing style, and how much just from how long the text is?
[click] The character n-gram classifier on the full texts, as on the RQ2 results slide.
[click] A classifier that sees only length (dashed) gets most of the way. For Dipper, the text adds nothing at T3: gain 0.00.
[click] Cut every text to its first 50 words, so length can't help: ChatGPT, PaLM and Dipper fall to 0.16–0.22, near chance 0.14. Only Pegasus keeps a clear signal (0.34).

Backup: truncation doesn't remove length completely (some texts are shorter than 50 words, sentence statistics remain), so cut originals still reach 0.50 and length-only gets 0.30 on them. The style-feature classifier on Dipper is worse than length alone at every round (−0.09 to −0.10).
-->

---
clicks: 1
section: Appendix
kicker: Supplementary · RQ1
heading: Every metric at T3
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
source: 'presentation/data/results.json (_meta) · regenerate with npm run data'
---

<Provenance />

<!--
Supplementary. Every results slide reads presentation/data/results.json, built from the committed CSVs by scripts/build_data.py, which also runs the consistency checks listed here.
-->

---
clicks: 5
section: Appendix
kicker: Supplementary · RQ3 · Feature space (exploratory)
heading: Every document is a point in feature space
source: 'Steps 0–4: 60 synthetic documents, 3 features (data/illustrative_cloud.ts) · step 5: one real standardised row and the cohort size from data/pca_rq3.json (scripts/compute_pca.py)'
---

<FeatureSpace3D />

<!--
Supplementary (Q&A). RQ3 flips the question: given a rewrite, which paraphraser produced it? To answer it we describe each text by numbers.
[click] One feature, average sentence length: the document is a position on a line.
[click] Add punctuation per 100 words: now it's a point in a plane.
[click] Add nouns per 100 words: a point in 3-D space. Each feature is one dimension.
[click] Do that for many documents and you get a cloud; similar writing sits close together. (These 60 documents are synthetic, for illustration.)
[click] Our real rewrites have 187 features each, so each one is a point in 187 dimensions. That strip is one real ChatGPT rewrite. We can't draw 187 axes, so we need a principled way to look at the cloud in two.
-->

---
clicks: 6
section: Appendix
kicker: Supplementary · RQ3 · A lens, not the classifier
heading: How PCA flattens a cloud
source: 'The 60 synthetic documents of the previous slide · standardisation, correlation matrix, eigenvectors, variances and projections computed exactly in the component (utils/geom3d.ts)'
---

<Pca3D />

<!--
Supplementary (Q&A). Same 60 synthetic documents as before.
[click] First, centre the cloud on its mean and put every feature in standard-deviation units, so no feature dominates because of its unit.
[click] Now take a line through the centre and drop every point's shadow onto it. Turn the line: the shadows spread out more or less. The direction where they spread the most, the most variance, is the first principal component. Here it captures 67%.
[click] The second component is the best direction perpendicular to the first: 26%.
[click] These two directions span a plane. Drop every point onto it.
[click] And turn to face that plane. This is an ordinary 2-D PCA plot: three dimensions became two, and we kept 92% of the variance.
[click] In symbols: the directions are the top eigenvectors of the covariance matrix. Two things to remember: PCA finds the directions along which the data varies most, and it never sees any labels. It is a lens for looking, not our classifier.
-->

---
clicks: 4
section: Appendix
kicker: Supplementary · RQ3 · The real feature space
heading: PCA on our rewrites
badge: exploratory
source: 'PCA scores from presentation/data/pca_rq3.json (scripts/compute_pca.py): 187 features, 2,136 rewrites, 178 documents, 31 articles · fitted once, no labels · exploratory, not a research result'
---

<PcaFingerprints />

<!--
Supplementary (Q&A). Now the real data: 2,136 paraphrase rewrites of an XSum subset (178 documents, 31 articles), 187 features each, PCA fitted once on all of them, without labels. The first two components hold under 10% of the variance.
[click] Colour each rewrite by its paraphraser, after the fit. They overlap heavily: in an ordinary PCA you can't see the fingerprints.
[click] Why? Look at one document: its 12 rewrites (four paraphrasers, three rounds) sit together. What a text is about moves its style features more than who rewrote it.
[click] So subtract each document's own average over its 12 rewrites. No paraphraser label is used. On the same axes, this is an exact shift, and the cloud contracts.
[click] Refit PCA on the centred features, and the paraphrasers' centres move apart. This is an exploratory picture for this talk, not part of the experiment, and it proves nothing on its own: two components keep about 10% of the variance. The test is the classifier on all 187 features: main RQ3 slides.

Q&A: the centring uses every rewrite of a document, so it is not something a classifier could do on a single unseen text; that is another reason this is only a visualisation.
-->

---
section: Appendix
kicker: Supplementary · RQ3 · Confusion
heading: Who is mistaken for whom (full corpus)
source: 'Extended analysis: full_ext_confusion.csv, full_ext_per_class_by_round.csv (data/sources/rq3_full) · all 7 datasets pooled · 95% article-bootstrap CIs on hover'
---

<SuppConfusion />

<!--
Supplementary (Q&A). Rows are true paraphrasers; cells are the share of that paraphraser's T3 texts given each label, so the diagonal is recall. PaLM is the weak class in every model (char n-grams 78% at T3, most often mistaken for Dipper; stylometric 69%, most often for ChatGPT). Per-class F1 rises for every paraphraser from T1 to T3. Macro-F1 is the mean of the four per-class F1s.
-->

---
section: Appendix
kicker: Supplementary · RQ3 · Cross-round
heading: Train on one round, test on another
source: 'Sam/results/rq3_fingerprint/full_scores_cross_round.csv, full_scores_leave_one_source_out.csv, full_typography_controls.csv (Sam''s full-corpus run; data/sources/rq3_full)'
---

<SuppCrossRound />

<!--
Supplementary (Q&A). Cross-round: train on one round's rewrites of the training articles, test on each round of the held-out articles (raw macro-F1, 7 datasets pooled). Trained on T1 only, both models score higher on T3 than on T1: the fingerprint does not change kind, it gets stronger. Leave-one-source-out and the typography controls are Sam's tables and are chance-corrected.
-->

---
section: Appendix
kicker: Supplementary · RQ3 · Length
heading: Is the strengthening just length?
source: 'Extended analysis steps 2–3: full_ext_length_comparison.csv (data/sources/rq3_full) · paired article bootstrap, same resampled articles for every quantity · raw macro-F1'
---

<SuppLength />

<!--
Supplementary (Q&A). Three answers on three scales. Absolute: length-only gains the most (+0.076 raw); every text model's gain minus length's is below zero pooled. Relative to the remaining F1 gap (1 − F1 at T1): text models close 27–38%, length 15%, larger in all 7 datasets. Length reweighting (a sensitivity analysis): 81–88% of the text models' gain survives. Say: "the strengthening is not only length". Don't say: "length-independent", "the linguistic models improve more", or anything causal. The "remaining F1 gap" is not an error rate.
-->

---
section: Appendix
kicker: Supplementary · RQ3 · Fingerprint evidence
heading: How a feature counts as distinctive
source: 'Extended analysis v2: full_ext_fingerprints.csv, full_ext_feature_patterns.csv (data/sources/rq3_full) · paired comparisons on the same original documents, T3'
---

<SuppFingerprintEvidence />

<!--
Supplementary (Q&A). The strict criterion compares each paraphraser with each competitor separately on the same documents; the first version compared with the competitors' mean and over-attributed features (Dipper's curly quotes made ChatGPT and Pegasus look distinctive). Counts depend on the |d| threshold; the ranking does not. The T0 comparison asks a different question: did the paraphraser move the feature away from its own originals?
-->

---
section: Appendix
kicker: Supplementary · RQ3 · Rigour
heading: Statistical design and reproducibility
source: 'results.json → rq3_full (reproduction, refit, cohort) · data/sources/rq3_full/MANIFEST.json · scripts/rq3_refit_disagreements.py (research worktree)'
---

<SuppRigor />

<!--
Supplementary (Q&A). Every full-corpus number is recomputed from Sam's cached predictions, and his seven published tables reproduce exactly. The importance analysis refits his fold models; 33 of 200,184 predictions differ, all near-ties in wp. That pattern is consistent with numerical platform differences, but the cause is not established. One cross-validation repeat on the full corpus: CIs do not include fold-split variability.
-->
