<!--
Archived slide blocks (removed from slides.md on 2026-12-08 when the deck was split into Part I, paraphrasing, and
Part II, translation, which Shushruth will contribute). Each block below is verbatim and starts with its "---"
separator; paste a block back into slides.md to restore it. Not read by Slidev (outside the deck).
-->
<!-- translation slide (RQ3, was slide 13) -->
---
clicks: 5
section: RQ3
kicker: RQ3 · Beyond paraphrasing
heading: Do translation models leave fingerprints too?
source: 'Two separate translation experiments, not pooled (data/translation.json) · top: Samer/results/rq3/*.csv, 193 XSum documents, 31 articles, 5 folds × 5 shufflings · bottom, provisional: PR #2 Shushruth/results/theseus_summary.json → C_identification (data/sources/rq3_translation_shushruth)'
---

<TranslatorFingerprints />

<!--
⏱ 0:35 · cumulative 5:50

Do translation models leave fingerprints too?
[click] In our round-trip experiment, XSum documents go from English to Spanish and back through three translators, three times.
[click] Three classes: guessing is 0.33, and every representation beats it.
[click] Character n-grams reach 0.74. NLLB is hardest to spot, and part of the signal is typography.
[click] Shushruth's separate experiment: 3,047 texts, four translators, through Spanish or Chinese, one round trip.
[click] The translator is identified 67.5% of the time, against 25% by chance; the intermediate language 79%, against 50%. Both leave a fingerprint.

Q&A: two separate experiments, never pooled and never compared with the paraphrasers; different translators, texts and protocols, so the panels share no axis. Ours: raw macro-F1, chance 1/3, 193 documents, 5 folds × 5 shufflings; typography control: char n-grams 0.730 → 0.670 when curly quotes and dashes are normalised (T1–T3). Shushruth's (PR #2, not merged): raw accuracy, not macro-F1; within Spanish 66.7%, within Chinese 72.1%; char 2–4-gram TF-IDF + logistic regression, 5 folds grouped by the corpus article key, typography normalised, one run, no CIs. Provisional: the report on main describes an earlier run with different results, so we wait for his confirmation of the authoritative run. Methods: supplementary slide 33.
-->

<!-- proposed extension 1 (was slide 14) -->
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
⏱ 0:30 · cumulative 6:20

Everything so far stayed in English. The next step we propose:
[click] Take English documents with known authorship, Human or AI.
[click] Machine-translate them forward into several languages. Each translation keeps its original label. (Spanish matches our round-trip work; the other languages are placeholders.)
[click] Two kinds of identity now coexist: who wrote the original, which we want to detect, and which system translated it. RQ3 tells us translators leave fingerprints too, so that's a confound we must control.
[click] This is separate from the completed round-trip experiments, which translate back to English and compare against the original.
-->

<!-- proposed extension 2 (was slide 15) -->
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
⏱ 0:30 · cumulative 6:50

[click] Condition 1, the reference: train and test in English.
[click] Condition 2, zero-shot: train in English, test on translations. Does the authorship signal survive translation without retraining?
[click] Condition 3: train and test in the target language. If 3 recovers what 2 lost, the signal is still there but expressed differently; if neither does, translation erased it.
[click] The slots are empty on purpose: this is a design, not a finding.
-->

<!-- translation methods (supplementary, was slide 33) -->
---
section: Appendix
kicker: Supplementary · RQ3 · Translator identification (Shushruth, provisional)
heading: How the 4 × 2 translator experiment was scored
source: 'data/translation.json → shushruth (scripts/build_translation_data.py) · PR #2 snapshot: data/sources/rq3_translation_shushruth (MANIFEST.json, identification_protocol.txt; scripts/sync_shushruth_sources.py)'
---

<SuppTranslatorId />

<!--
Supplementary (Q&A). Shushruth's numbers are raw accuracy over 24,376 round trips (12,188 within one pivot). The "κ" in his summary is (accuracy − 1/k)/(1 − 1/k), a fixed uniform-chance correction; with every text in all eight cells the classes are exactly balanced, so it coincides with Cohen's κ here, but we report accuracy. Folds are grouped by the corpus article key. Status: provisional until he confirms which run is authoritative; the report on main describes an earlier three-translator run with different values, and we have not reconciled or edited it.
-->
