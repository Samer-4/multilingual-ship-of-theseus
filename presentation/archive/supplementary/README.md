# Archived: supplementary and appendix slides

Taken out of the active deck on 2026-12-08 when the complete team talk was assembled (Part I, Part II, collective
conclusion), so that the deck contains only the slides we present. Nothing was deleted:

- `removed-slides.md` holds the 16 slide blocks verbatim (frontmatter, component tag, speaker notes), in their former
  order. They were slides 15–30 of the two-part deck.
- Their **components stay where they are** and still build, so restoring a slide only needs its block.
- Their **data is still built**: `npm run data` writes the same `results.json` (all RQ1, RQ2 and RQ3 blocks, the
  provenance checks), and `data/pca_rq3.json`, `data/examples.json` and the RQ3 snapshot in `data/sources/rq3_full/`
  are unchanged.

| Former # | Slide | Component | Owner |
|---|---|---|---|
| 15 | BLEU counts shared words; BERTScore matches meaning | `rq1/WordingMeaning` | Sam (method) |
| 16 | Style is how something is written | `rq1/StyleExplainer` | Sam (method) |
| 17 | Train on originals, test on unseen articles | `rq2/ClassifierPipeline` | Sam (method) |
| 18 | How hard you paraphrase matters | `rq1/IntensityMatters` | Sam (extra finding) |
| 19 | The leftover source signal is mostly text length | `rq2/MostlyLength` | Sam (extra finding) |
| 20 | Every metric at T3 | `core/MetricStrip` | S1 |
| 21 | Retained attribution at T3, per dataset | `core/RetainedHeatmap` | S2 |
| 22 | Where every number comes from | `core/Provenance` | S3 (provenance) |
| 23 | Every document is a point in feature space | `rq3/FeatureSpace3D` | RQ3 supplementary |
| 24 | How PCA flattens a cloud | `rq3/Pca3D` | RQ3 supplementary |
| 25 | PCA on our rewrites | `rq3/PcaFingerprints` | RQ3 supplementary (exploratory) |
| 26 | Who is mistaken for whom (full corpus) | `rq3/SuppConfusion` | RQ3 supplementary |
| 27 | Train on one round, test on another | `rq3/SuppCrossRound` | RQ3 supplementary |
| 28 | Is the strengthening just length? | `rq3/SuppLength` | RQ3 supplementary |
| 29 | How a feature counts as distinctive | `rq3/SuppFingerprintEvidence` | RQ3 supplementary |
| 30 | Statistical design and reproducibility | `rq3/SuppRigor` | RQ3 supplementary |

The click-by-click descriptions of these slides are in `walkthrough-sections.md` here.

## Restoring

Paste the wanted blocks from `removed-slides.md` after the last active slide in `slides.md` (after the collective
conclusion's `src:` block), then update: slide numbers in their notes and sources, the hard-coded slide references in
`components/core/Provenance.vue` (PCA, worked examples, RQ3 example) and `rq3/FeatureSpace3D.vue` / `rq3/Pca3D.vue`
comments, `package.json → check:reverse`, the walkthrough and the README.
