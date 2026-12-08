# The Ship of Theseus: animated research presentation

A 10-minute Slidev deck for the Multilingual Ship of Theseus project (CS 6120). It has 17 main slides, 3 method slides in the appendix and 3 more supplementary ones. Every chart is hand-built SVG animated with GSAP, formulas use KaTeX, and every result comes from `data/results.json`, which a script builds from the committed result tables. Fonts, KaTeX and all data are bundled, so the deck runs **offline**.

## Run it

```bash
cd presentation
npm install
npm run dev        # http://localhost:3030 · press P for presenter mode (notes + timer), O for overview
npm run build      # static site in dist/ (open with any static server; works without internet)
```

Navigate with ←/→ or space. Each click plays one animation step forward. Going back plays it in reverse. Entering a slide from the next slide shows its final state.

## Slide map (8:10 of content + 1:50 buffer; A1–A3 are method slides moved to the appendix)

| # | Slide | Component | Clicks | Time | Evidence |
|---|---|---|---|---|---|
| 1 | The Ship of Theseus | `intro/ShipScene` (intro) | 4 | 0:20 | illustration |
| 2 | What if the ship were a document? | `intro/ShipToText` | 4 | 0:20 | real chain (sci_gen-694, ChatGPT), retention 8 → 6 → 5 → 4 of 8, checked with `lexical_scores` |
| 3 | 7 datasets · 7 sources · 4 paraphrasers · 3 rounds | `intro/ScaleTree` | 4 | 0:20 | actual counts |
| 4 | RQ1 results | `rq1/DecayCurves` | 3 | 0:30 | actual (BLEU, style, BERTScore, MPNet); retained scale explained in the caption |
| 5 | What gets lost first | `rq1/WhatGetsLost` | 2 | 0:25 | actual (style families, entity/number recall, sentence coverage at T3) |
| 6 | Paraphrase strength | `rq1/IntensityMatters` | 2 | 0:25 | actual (intensity settings, per-round word edit rate) |
| 7 | Four classifiers | `rq2/FourClassifiers` | 3 | 0:25 | one real item and its ChatGPT T3 rewrite: real features and full-corpus predictions |
| 8 | RQ2 results | `rq2/AttributionCurves` | 2 | 0:30 | actual (curves, retained share at T3) |
| 9 | Mostly length | `rq2/MostlyLength` | 3 | 0:25 | actual (full text vs length-only vs 50-word truncation) |
| 10 | ChatGPT relabels | `rq2/ChatGPTRelabels` | 4 | 0:30 | actual (OpenAI takeover by dataset, PaLM check) |
| 11 | Every document is a point in feature space | `rq3/FeatureSpace3D` | 5 | 0:20 | illustrative 3-D cloud → actual dimensionality (187) and one real feature row |
| 12 | How PCA flattens a cloud | `rq3/Pca3D` | 6 | 0:35 | illustrative cloud, PCA computed exactly |
| 13 | PCA on our rewrites | `rq3/PcaFingerprints` | 4 | 0:30 | exploratory: real PCA computed for this deck |
| 14 | RQ3 results | `rq3/FingerprintResults` | 4 | 0:35 | actual (matched XSum) |
| 15 | Can identity cross languages? | `multilingual/CrossLingualFlow` | 4 | 0:30 | proposed |
| 16 | Cross-lingual design | `multilingual/CrossLingualDesign` | 4 | 0:30 | proposed, empty slots |
| 17 | What remains of the ship? | `intro/ShipScene` (finale) | 4 | 1:00 | summary without numbers; qualified results in the notes |
| 18 (A1) | Wording and meaning | `rq1/WordingMeaning` | 4 | 0:35 | toy pairs: BLEU checked against sacrebleu; real roberta-large L17 cosines, score from `bert_score` |
| 19 (A2) | Style | `rq1/StyleExplainer` | 3 | 0:25 | real spaCy parse of a toy sentence → actual ChatGPT T3 family scores |
| 20 (A3) | Protocol and score | `rq2/ClassifierPipeline` | 4 | 0:30 | schematic split → actual full-corpus 7×7 T0 matrix |
| 21–23 (S1–S3) | Every metric at T3 · RQ2 by dataset · provenance | `core/*` | ≤1 | Q&A | actual |

`PRESENTATION_WALKTHROUGH.md` describes every slide click by click (what appears, what moves, the numbers shown, the evidence type, caveats and transitions), for writing the speaking script.

The badge in each slide's top-right corner states the kind of evidence on the slide: **Actual results**, **Computed from research data for this deck**, **Exploratory view** (computed for this deck, not a research result), **Illustrative example**, **Illustrative example → actual results**, or **Proposed design**. The finale has no badge because it shows no data.

## Updating the results

All numbers flow through one file:

```
Sam/results/**/*.csv ──scripts/build_data.py──▶ data/results.json ──▶ data/index.ts ──▶ components
data/manual/multilingual_extension.json ─────────┘
```

1. Update or regenerate the research CSVs. File names and columns must stay the same.
2. Run `npm run data` (standard-library Python, no environment needed).
3. Reload the deck. Curves, bars, labels and the finale recap all recompute.

`build_data.py` runs 32 consistency checks and stops on a failure. Among them: style = mean of the 5 family means, the full-corpus confusion counts reproduce the T0 macro-F1 (0.70), 583,870 pairs, per-dataset originals sum to the pooled count, and 178 × 4 × 3 RQ3 texts. Sources (with hashes), checks and missing inputs are written to `results.json → _meta`. The RQ2 example (slide 7, `data/rq2_example.json`) comes from `scripts/build_rq2_example.py` (needs spaCy and Sam's derived RQ2 parquet files). The RQ2 confusion counts come from `Sam/scripts/rq2_confusion.py` (needs `Sam/data/derived/rq2_full_predictions.parquet`). `Sam/results/rq3_fingerprint` has been re-run paraphrase-only and no longer matches the RQ3 builder; until the RQ3 slides are rebuilt, `build_data.py` keeps the previous RQ3 block and records it under `_meta.stale` and shown on the provenance slide.

**Forward-translation results (slide 16):** fill `conditions[*].results[<lang>]` in `data/manual/multilingual_extension.json` with `{"f1": .., "lo": .., "hi": ..}`, then run `npm run data`. Empty slots turn into bars automatically. Languages and translators marked `placeholder: true` are shown with an asterisk.

**Full-corpus RQ3:** when `Sam/results/rq3_fingerprint/full_scores_main.csv` exists, `build_data.py` imports it into `results.rq3.full_corpus`. Slide 16 still shows the matched cohort until it is switched over.

### Derived data (needs the research environment)

These outputs are committed in `data/`, so the deck builds without Python. Regenerate them only if the corpus or method changes. Each takes 1–2 minutes locally.

```bash
PYTHON=../Sam/.venv-research/bin/python npm run data:pca       # data/pca_rq3.json         (slides 13, 15)
PYTHON=../Sam/.venv-research/bin/python npm run data:chain     # data/chain_candidates.json (slide 2: how the example was chosen)
PYTHON=../Sam/.venv-research/bin/python npm run data:examples  # data/examples.json        (slides 2, 4, 5, 6)
```

- `compute_pca.py` rebuilds the RQ3 matched cohort (178 documents, 31 articles, asserted). It computes Samer's 187 stylometric features with `pilot.attribution`. It then fits median-impute + standardise + PCA **once** on the pooled T1–T3 texts and projects T0 and every round into that space, in two views: raw, and document-centred (each document's mean over its 12 rewrites removed; paraphraser labels are never used). It needs the SoT corpus next to the repo (`--sot` to override).
- `find_chain_example.py` searches all 7 datasets for real T0→T3 chains (one paraphraser) whose content-word retention falls at every round, ranks them by MPNet similarity to T0 and closeness to an 8 → 6 → 5 → 4 profile, and writes the top 25 to `chain_candidates.json`. 1,026 chains pass the filters.
- `build_examples.py` takes the chosen chain (`--chain sci_gen BigScience sci_gen-694 chatgpt` by default), classifies every word as kept / new / stop word, and asserts that the kept words reproduce `pilot.metrics.lexical_scores`' `word_retention` exactly. It also produces a sacrebleu check of the BLEU toy pair, the roberta-large layer-17 cosine matrix **including the ⟨s⟩ ⟨/s⟩ markers** (so the slide's P, R and F1 equal `bert_score.score`; the word-only values are kept too), and a spaCy parse.
- The 3-D cloud of slides 13–14 is not data: `data/illustrative_cloud.ts` draws 60 synthetic documents from a seeded correlated normal. The PCA on slide 14 (standardisation, correlation matrix, Jacobi eigenvectors, projections) is computed from those points in `utils/geom3d.ts`.

## Changing an animation

Every animated slide is one Vue component built on `composables/useStepTimeline.ts`:

```ts
useStepTimeline(root, (tl) => {
  tl.to(q('.a'), { opacity: 1 })          // step 1
  tl.addLabel('s1')
  tl.to(q('.b'), { x: 0 }, 's1')          // step 2
  tl.addLabel('s2')
}, { init: () => gsap.set(q('.b'), { x: -40 }) })
```

- Click *n* shows the state at label `s<n>`. The slide's frontmatter `clicks:` must equal the number of labels after `s0`.
- Put initial states in `init`, and use only `.to()`/`.set()` in the timeline. That keeps every step reversible and makes jumps (overview, presenter preview, print) land on the exact state.
- Colours, paraphraser markers and section names are in `theme/tokens.ts`. Chart helpers (scales, CI bands, seeded RNG) are in `utils/chart.ts`.
- The 3-D slides (13, 14) tween numbers in a `reactive` state object instead of DOM properties (`tl.to(S, { yaw: …, std: 1 })`); Vue re-projects the scene from that state on every frame, so seeking and reversing work the same way.

Pitfalls this deck already works around:

- **UnoCSS attributify is on in Slidev.** SVG attributes like `font-size="14"` would become CSS utilities; `uno.config.ts` drops them. Class names that are themselves utilities (`p3`, `pt`, `outline`, `pe`, `grid`, …) get real CSS: pick distinctive class names.
- **GSAP transforms replace an SVG `transform` attribute.** Put the static `translate(...)` on an outer `<g>` and animate an inner `<g>`.
- **Draw-on strokes:** hide them with `strokeDasharray: \`${L} ${L + 8}\``, `strokeDashoffset: L + 4`, so round caps leave no dot.

## Checks

```bash
npm run dev                # in one terminal
npm run check              # every slide × click state → render-check/*.png, console errors, canvas overflow
npm run check -- --overlap # also report overlapping visible text boxes
npm run check:reverse      # keyboard forward/back through the slides changed in the refinement pass → render-reverse/*.png
```

Both use the installed Google Chrome through `playwright-core` (no browser download; set `CHROME=` to override). Last run (refinement pass): 107 states rendered with no console errors and no canvas overflow; the overlap check reports only bounding-box false positives (rotated matrix labels on slides 5 and 11, a wrapped inline phrase on slide 9, the large counter on slide 1). 127 keyboard-navigated states on the 13 changed slides matched the direct loads (worst mean pixel difference 0.72/255). The built `dist/` makes no external network requests. `npm run export` (PDF) additionally needs `playwright-chromium`.

## Layout

```
slides.md                   deck: frontmatter per slide + speaker notes with timing
layouts/stage.vue           kicker, heading, evidence badge, source line, section progress
components/{intro,rq1,rq2,rq3,multilingual,core}/   one component per animated slide (+ Tex, legends, supplementary charts)
composables/useStepTimeline.ts   click ↔ GSAP timeline bridge
data/                       results.json, examples.json, pca_rq3.json, chain_candidates.json, illustrative_cloud.ts, manual/, index.ts
scripts/                    build_data.py, compute_pca.py, find_chain_example.py, build_examples.py, check_render.mjs, check_reverse.mjs
styles/, theme/, utils/ (chart.ts, geom3d.ts), uno.config.ts, public/favicon.svg
PRESENTATION_WALKTHROUGH.md click-by-click description of the implemented deck
```
