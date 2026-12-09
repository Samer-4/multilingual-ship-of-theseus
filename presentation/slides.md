---
theme: default
title: The Ship of Theseus — what remains of a text after it is rewritten?
info: |
  CS 6120 (Northeastern) research presentation: Multilingual Ship of Theseus.
  Sam Wong · Samer Ahmed · Shushruth Vijay Kallutla. Results are read from data/results.json and data/degree_zero.json (see README).
author: Sam Wong, Samer Ahmed, Shushruth Vijay Kallutla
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
provenance: 'Original illustration'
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
source: 'Data: Ship of Theseus corpus (Tripto et al., 2024)'
provenance: 'Ship of Theseus corpus (Tripto et al.), sci_gen_paraphrased.csv · chain chosen by scripts/find_chain_example.py · retention checked with pilot.metrics.lexical_scores'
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
source: 'Data: Ship of Theseus corpus (Tripto et al., 2024)'
provenance: 'Sam/results/rq2_attribution/full_scores.csv (per-dataset counts) · Sam/results/sot_analysis/decay_curves.csv · Sam/RQ1_SOT_Results.md'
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
provenance: 'Sam/results/sot_analysis/decay_curves.csv, style_vs_content.csv, convergence_round1_share.csv, floors_by_dataset.csv · 16,682 originals, 2,996 articles, 7 datasets · 95% article bootstrap CIs'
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
provenance: 'Sam/results/sot_analysis/style_blocks_T3.csv, decay_curves.csv (entity, number recall, sentence coverage), information_curves.csv · 16,682 originals, 7 datasets'
---

<WhatGetsLost />

<!--
⏱ 0:25 · cumulative 1:55

Which parts of a text go first?
[click] Style, family by family. Punctuation is the most fragile family for every paraphraser: only 0.18 (Dipper) to 0.39 (PaLM) of the original punctuation habits survive. Syntax and character n-grams hold best.
[click] Facts. ChatGPT keeps the most: 81% of named entities and 65% of numbers. Dipper keeps 38% of names and 14% of numbers. Pegasus covers the most original sentences but drops the names inside them. 75–97% of T3 rewrites trigger at least one content warning; these are heuristic flags, not confirmed errors. So meaning mostly survives while the writer's habits go, which is our bridge to RQ2.

Backup: a paraphrased name counts as a loss (e.g. "the US" for "the United States"). By source, texts written by Eleuther-AI lose the most style (Dipper keeps 0.08); OpenAI and LLaMA texts keep the most.
-->

---
clicks: 3
section: RQ2
kicker: RQ2 · Who wrote the original?
heading: Four classifiers guess the source
provenance: 'One real eli5 item (eli5-16773, Human) and its ChatGPT T3 rewrite · features: pilot.attribution · predictions: rq2_full.py, opening removed, vote over 5 repeats · presentation/scripts/build_rq2_example.py'
---

<FourClassifiers />

<!--
⏱ 0:25 · cumulative 2:20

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
provenance: 'Sam/results/rq2_attribution/full_scores.csv, full_retained_by_dataset.csv · 7 datasets pooled · char 2–5-grams · shared opening removed · 95% article bootstrap CIs'
---

<AttributionCurves />

<!--
⏱ 0:30 · cumulative 2:50

All seven datasets, 16,682 originals. The score is macro-F1: the F1 averaged over the seven sources, so every source counts equally; chance is 0.14. Every LLM text starts with the first ~30 words of the human article, so we remove that shared opening from every text. Originals are identified at macro-F1 0.70.
[click] After paraphrasing: Pegasus 0.46, PaLM 0.37, Dipper 0.30, ChatGPT 0.26 at T3. Round 1 does most of it, but the decline continues to T3 for every paraphraser.
[click] As a share of the originals' lead over chance: Pegasus keeps 56% of the source signal, PaLM 41%, Dipper 28%, ChatGPT 21%. Pegasus keeps the most in every dataset; ChatGPT the least in six of seven (only 8% in eli5).

Backup: removing the shared opening leaves T0 scores the same or higher, so the opening carries content, not the source signal. The word n-gram and style-feature classifiers give the same ranking.
-->

---
clicks: 4
section: RQ2
kicker: RQ2 · Results
heading: ChatGPT relabels its input as its own family
provenance: 'Sam/results/rq2_attribution/full_rewriter_takeover.csv · T3 · char n-grams · shared opening removed'
---

<ChatGPTRelabels />

<!--
⏱ 0:30 · cumulative 3:20

The classifier isn't only losing the source. Look at where ChatGPT's rewrites go.
[click] Among texts whose true source is not OpenAI, the originals are attributed to OpenAI 1–10% of the time (4% overall).
[click] After three ChatGPT rewrites: 55%, and in every dataset, from 33% (yelp) to 74% (eli5). ChatGPT's low attribution score is largely a systematic relabelling toward its own family.
[click] Is this general? PaLM is also a source class. PaLM rewrites are attributed to PaLM 16% of the time, against 5% for originals, but Dipper's rewrites even more often (19%). So there is no PaLM-specific takeover.
[click] So: what if the original identity is not simply disappearing, but being replaced?
-->
---
clicks: 5
section: RQ3
kicker: RQ3 · Which model rewrote the text?
heading: Can we identify the rewriter?
provenance: 'Protocol: Sam/scripts/rq3_full.py, pilot.attribution.make_model · counts: results.json → rq3_full.cohort (data/sources/rq3_full) · cards, article blocks and probabilities are illustrative'
---

<RewriterPipeline />

<!--
⏱ 0:25 · cumulative 3:45

If the original identity is being replaced, by whom? RQ3 flips the label: not who wrote the original, but which model rewrote it.
[click] The classifier sees one rewritten text, from any round.
[click] Two hundred thousand rewrites, all seven datasets.
[click] The same four representations as RQ2,
[click] the same split by article,
[click] and one logistic regression each: the most probable of the four paraphrasers wins.

Q&A: char_wb 2–5-gram TF-IDF (200k features) and word 1–2-grams with C = 10; stylometric and length features median-imputed and standardised with C = 1; balanced class weights; 5 article folds × 1 repeat on the full corpus; separate models per dataset; trained on pooled T1–T3, scored per round. The probability bars are illustrative: the cached predictions store labels, not probabilities.
-->

---
clicks: 4
section: RQ3
kicker: RQ3 · Full corpus, 7 datasets
heading: The fingerprint strengthens with every rewrite
provenance: 'Sam/results/rq3_fingerprint/full_scores_main.csv (Sam''s run) · T3 − T1: extended analysis, full_ext_round_effects.csv · data/sources/rq3_full · 95% article-bootstrap CIs'
---

<FullCorpusCurves />

<!--
⏱ 0:30 · cumulative 4:15

Macro-F1 for naming the paraphraser, by round; guessing gives 0.25. No T0: before the first rewrite there is no paraphraser to find.
[click] The text features start high and keep rising.
[click] Length alone sits far lower.
[click] Character n-grams reach 0.90 after three rewrites.
[click] All four improve from T1 to T3, in all seven datasets: the more a text is paraphrased, the easier the paraphraser is to name. Caution: length gains the most in absolute terms.

Q&A: 0.90 is macro-F1, not accuracy. The length-adjusted analyses are in the appendix. Raw gains T1→T3: char +0.061, word +0.070, stylometric +0.065, length +0.076. Relative to the remaining F1 gap the text models close 27–38% vs 15% for length, and 81–88% of their gain survives the length reweighting (supplementary). CIs are ±0.004 or less at this sample size.
-->

---
clicks: 4
section: RQ3
kicker: RQ3 · What does the classifier use?
heading: What is the classifier actually learning?
provenance: 'Extended analysis step 5: full_ext_permutation_importance.csv (stylometric classifier, held-out folds, T1–T3 pooled, 7 datasets, 5 shuffles) · the 6-document matrix and its predictions are illustrative'
---

<PermutationImportance />

<!--
⏱ 0:30 · cumulative 4:45

What does the style classifier rely on?
[click] Start with the trained classifier on held-out documents: 0.81 macro-F1.
[click] Now shuffle one family, the part-of-speech rates, across documents, and leave everything else intact.
[click] Score again: 0.57. The drop is how much the classifier relied on that family.
[click] Do it for every family: grammar and function words matter most, punctuation and typography less. That's predictive reliance, not cause, and families overlap.

Q&A: it explains the stylometric classifier only, not the n-gram models. Each family's columns are shuffled jointly across the held-out fold (a document's block moves as one piece), 5 shuffles, refit Sam's fold models (99.98% agreement with his predictions). Overlapping families share information (e.g. the cc label and CCONJ), so drops are not additive; syntactic distance/depth (0.007) and capitalisation (0.006) are not shown.
-->

---
clicks: 6
section: RQ3
kicker: RQ3 · Individual fingerprints
heading: Four paraphrasers, different linguistic fingerprints
provenance: 'Example: yelp-34509 (LLAMA source), T0 and the four T3 rewrites, verbatim (data/fingerprint_example.json, scripts/find_fingerprint_example.py) · aggregates: full_ext_fingerprints.csv, paired check, T3, 7 datasets'
---

<ParaphraserFingerprints />

<!--
⏱ 0:35 · cumulative 5:20

Here's one real review from the corpus,
[click] and its four third-round rewrites.
[click] ChatGPT uses longer words: 5.17 characters, against 4.62 in the originals.
[click] Dipper adds curly quotes, "very" and "but", though most of its 29 distinctive features aren't typographic.
[click] Pegasus chops text into short sentences with few commas.
[click] PaLM has no single distinctive feature, yet character n-grams still find it 78% of the time.
[click] The review only illustrates the averages. The point: paraphrasing doesn't just erase the author's style; it adds a recognisable style of its own.

Q&A: criterion and thresholds in the supplementary slides (|d| ≥ 0.2 against each competitor on the same documents, CI excludes 0, ≥ 6 of 7 datasets). Excerpts are the first whole sentences of each text, unedited; all five texts are byte-identical to the experiment's texts. "24 of 29 not typographic": the other 5 are 4 curly-quote marks and the em dash. PaLM's zero means no single feature passes the strict test; which feature combinations drive its char n-gram identification is not established.
-->

---
clicks: 4
section: Part I
bare: true
provenance: 'Part I · summary of slides 4, 7 and 10 · the qualified numbers are in the speaker notes'
---

<ShipScene mode="finale" />

<!--
⏱ 1:00 · cumulative 6:20 · end of Part I (Part II follows)

Back to the ship. Every plank has been replaced.
[click] Meaning survives. After three paraphrases, sentence-embedding similarity (MPNet) still keeps 0.68–0.86 of the way from an unrelated text to the original, while exact wording (BLEU) keeps 0.07–0.31. BERTScore sits only slightly above style (+0.01 to +0.10), so "meaning" here means the overall content, not the exact phrasing.
[click] Original style fades. Style retention falls to 0.36–0.57, and a classifier that names the source of an original at macro-F1 0.70 drops to 0.26–0.46 after three rounds. For ChatGPT, 55% of rewrites are attributed to OpenAI.
[click] New fingerprints emerge. Across all seven datasets the paraphraser itself is named at macro-F1 0.84 after one rewrite and 0.90 after three, against chance 0.25; length alone reaches only 0.56.
[click] So: a document can preserve what it says while losing the identity of who said it.

That closes Part I. Part II takes the ship through translation and asks one more question: does what the text asserts survive?
-->

---
# PART II · Translation and truth (Shushruth Vijay Kallutla): his slides 2 to 11 from pull request 2 (commit dbcae44),
# imported as one file. To refresh after he updates his deck, rebuild pages/part2-translation.md from his
# journey-to-the-west.md and reapply the changes listed at its top. Keep section Multilingual on his slides.
# Never write three hyphens inside these comment lines: Slidev would end the frontmatter there.
src: ./pages/part2-translation.md
---
