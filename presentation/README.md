# The Ship of Theseus: animated research presentation

A Slidev deck for the Multilingual Ship of Theseus project (CS 6120), the complete team talk: **Part I · Paraphrasing and authorial identity** (slides 1–13), and **Part II · Translation and truth** by Shushruth Vijay Kallutla (slides 14–23, from pull request #2), ending on his Part II conclusion. There are no supplementary slides in the active deck (archived in `archive/supplementary/`; the former collective conclusion is in `archive/collective-conclusion/`). Every chart is hand-built SVG animated with GSAP, formulas use KaTeX, and every result comes from `data/results.json` (Part I) or `data/degree_zero.json` (Part II), which scripts build from the committed result tables. Fonts, KaTeX and all data are bundled, so the deck runs **offline**. The allocated time is currently 12:20, over the 10:00 limit (see the walkthrough).

## Run it

```bash
cd presentation
npm install
npm run dev        # http://localhost:3030 · press P for presenter mode (notes + timer), O for overview
npm run build      # static site in dist/ (open with any static server; works without internet)
```

Navigate with ←/→ or space. Each click plays one animation step forward. Going back plays it in reverse. Entering a slide from the next slide shows its final state.

## Slide map (12:20 allocated; over the 10:00 limit, see the walkthrough's timing table)

| # | Slide | Component | Clicks | Time | Evidence |
|---|---|---|---|---|---|
| 1 | The Ship of Theseus | `intro/ShipScene` (intro) | 4 | 0:20 | illustration |
| 2 | What if the ship were a document? | `intro/ShipToText` | 4 | 0:20 | real chain (sci_gen-694, ChatGPT), retention 8 → 6 → 5 → 4 of 8, checked with `lexical_scores` |
| 3 | 7 datasets · 7 sources · 4 paraphrasers · 3 rounds | `intro/ScaleTree` | 4 | 0:20 | actual counts |
| 4 | RQ1 results | `rq1/DecayCurves` | 3 | 0:30 | actual (BLEU, style, BERTScore, MPNet); retained scale explained in the caption |
| 5 | What gets lost first | `rq1/WhatGetsLost` | 2 | 0:25 | actual (style families, entity/number recall, sentence coverage at T3) |
| 6 | Four classifiers | `rq2/FourClassifiers` | 3 | 0:25 | one real item and its ChatGPT T3 rewrite: real features and full-corpus predictions |
| 7 | RQ2 results | `rq2/AttributionCurves` | 2 | 0:30 | actual (curves, retained share at T3) |
| 8 | ChatGPT relabels | `rq2/ChatGPTRelabels` | 4 | 0:30 | actual (OpenAI takeover by dataset, PaLM check) |
| 9 | Can we identify the rewriter? | `rq3/RewriterPipeline` | 5 | 0:25 | schematic pipeline (illustrative blocks and probabilities, labelled) → actual counts and settings |
| 10 | The fingerprint strengthens with every rewrite | `rq3/FullCorpusCurves` | 4 | 0:30 | actual (full corpus, 7 datasets, raw macro-F1, paired bootstrap gains; no T0 point) |
| 11 | What is the classifier actually learning? | `rq3/PermutationImportance` | 4 | 0:30 | illustrative matrix and four-step method strip (labelled) → actual permutation importance |
| 12 | Four paraphrasers, different fingerprints | `rq3/ParaphraserFingerprints` | 6 | 0:35 | one real corpus example (yelp-34509, verbatim) + actual aggregates; closing takeaway |
| 13 | What remains of the ship? (Part I conclusion) | `intro/ShipScene` (finale) | 4 | 1:00 | summary without numbers; full-corpus results in the notes |
| 14 | The journey for truth | inline HTML (`pages/part2-translation.md`) | 3 | 0:40 | public-domain images + one commentary image |
| 15 | Not "who is the author?" but "is it still true?" | inline HTML | 0 | 0:30 | framing |
| 16 | The ring and the tower | `degreezero/DzRingTower` | 3 | 0:35 | conceptual; Derrida quotations |
| 17 | Two carpenters: translator and pivot | `degreezero/DzDesign` | 2 | 0:30 | design (paraphrase reference hidden) |
| 18 | The author fades, the translator signs | `degreezero/DzIdentity` | 3 | 0:55 | actual (paraphrase row hidden) |
| 19 | Round trips change what a text asserts | `degreezero/DzContradiction` | 3 | 0:35 | actual (paraphrase row hidden) |
| 20 | Names carry the Chinese excess | `degreezero/DzNames` | 4 | 0:35 | actual + curated examples |
| 21 | Keeping the author is not keeping the truth | `degreezero/DzAuthorTruth` | 3 | 0:35 | actual (paraphrase point hidden) |
| 22 | Choosing without the original | `degreezero/DzSteering` | 3 | 0:35 | actual |
| 23 | Let the author go; keep what was said | inline HTML | 0 | 0:30 | Part II conclusion · last slide |

`PRESENTATION_WALKTHROUGH.md` describes every slide click by click (what appears, what moves, the numbers shown, the evidence type, caveats and transitions), for writing the speaking script.

No slide in the active deck carries a badge; illustrative parts are labelled on the slide itself.

## Updating the results

All numbers flow through one file:

```
results/**/*.csv ────────────────────────────scripts/build_data.py──▶ data/results.json ───┐
data/sources/rq3_full/ (validated snapshot) ─────┘                                         ├─▶ data/index.ts / components
data/manual/multilingual_extension.json ─────────┘                                         │
results/round_trip_translation/*.json ──scripts/build_degree_zero.py──▶ data/degree_zero.json ──┘ (Part II)
```

`npm run data` builds Part I's `results.json`; `npm run data:jttw` builds Part II's `degree_zero.json` (22 checks; his script). The paraphrase and translation data are separate files and are never pooled. The translation material that was briefly in the RQ3 section is archived in `archive/translation/`; its pipeline still runs on its own (`npm run data:translation`).

1. Update or regenerate the research CSVs. File names and columns must stay the same.
2. Run `npm run data` (standard-library Python, no environment needed).
3. Reload the deck. Curves, bars, labels and the finale recap all recompute.

`build_data.py` runs 339 consistency checks and stops on a failure (31 for the corpus, RQ1 and RQ2; 308 for RQ3). Among them: style = mean of the 5 family means, the full-corpus confusion counts reproduce the T0 macro-F1 (0.70), 583,870 pairs, per-dataset originals sum to the pooled count, 200,184 = 16,682 × 12 RQ3 rewrites, and the RQ3 snapshot matches its manifest and reproduces Sam's 7 published tables. The archived translation pipeline (`npm run data:translation`) runs 75 checks of its own. Sources (with hashes), checks and missing inputs are written to `results.json → _meta`. The RQ2 example (slide 6, `data/rq2_example.json`) comes from `scripts/build_rq2_example.py` (needs spaCy and the derived RQ2 parquet files in `data/derived/`). The RQ2 confusion counts come from `experiments/rq2_attribution/rq2_confusion.py` (needs `data/derived/rq2_full_predictions.parquet`). The earlier matched-cohort RQ3 block (and its stale fallback) is gone: the RQ3 slides read the full-corpus snapshot only.

**Proposed forward-translation design:** its two slides were removed from the active deck (archived in `archive/translation/removed-slides.md`); `data/manual/multilingual_extension.json` is still copied into `results.json → multilingual`.

**Full-corpus RQ3 (slides 9–12; the RQ3 supplementary slides are archived):** `build_data.py` reads `data/sources/rq3_full/`, a validated snapshot of Sam's 7 full-corpus tables and the extended analysis (`MANIFEST.json`: SHA-256, origin, reproduction gate). Refresh it with `npm run sync:rq3 -- --from <results/rq3_fingerprints of the run>`, which refuses the copy unless the reproduction gate passes.

**Part II (slides 14–23):** `pages/part2-translation.md` holds Shushruth's slides 2–11 from `journey-to-the-west.md` (PR #2, commit `dbcae44`), imported by one `src:` block in `slides.md`. His components, data and images are byte-identical to his commit; his study files (now `experiments/round_trip_translation/` and `results/round_trip_translation/`) differ only by path updates in his scripts and README. Two kinds of change, both listed at the top of that page: the paraphrase references on four charts are hidden with `:paraphrase-ref="false"` (a switch whose default keeps his standalone deck unchanged) together with the matching sentences in his notes, and cumulative times are added to his timing marks. His title slide is not used. His standalone deck still runs: `npm run dev:jttw` (port 3031). To take an update from him, rebuild the page from his file and reapply those changes.

**Collective conclusion:** archived in `archive/collective-conclusion/` (restore instructions there); the talk ends on slide 23.

### Derived data (needs the research environment)

These outputs are committed in `data/`, so the deck builds without Python. Regenerate them only if the corpus or method changes. Each takes 1–2 minutes locally.

```bash
PYTHON=python npm run data:pca       # data/pca_rq3.json         (archived PCA slides)
PYTHON=python npm run data:chain     # data/chain_candidates.json (slide 2: how the example was chosen)
PYTHON=python npm run data:examples  # data/examples.json        (slide 2; archived method slides)
```

- `compute_pca.py` rebuilds the RQ3 matched cohort (178 documents, 31 articles, asserted). It computes Samer's 187 stylometric features with `ship_of_theseus.stylometry`. It then fits median-impute + standardise + PCA **once** on the pooled T1–T3 texts and projects T0 and every round into that space, in two views: raw, and document-centred (each document's mean over its 12 rewrites removed; paraphraser labels are never used). It needs the SoT corpus next to the repo (`--sot` to override).
- `find_chain_example.py` searches all 7 datasets for real T0→T3 chains (one paraphraser) whose content-word retention falls at every round, ranks them by MPNet similarity to T0 and closeness to an 8 → 6 → 5 → 4 profile, and writes the top 25 to `chain_candidates.json`. 1,026 chains pass the filters.
- `build_examples.py` takes the chosen chain (`--chain sci_gen BigScience sci_gen-694 chatgpt` by default), classifies every word as kept / new / stop word, and asserts that the kept words reproduce `ship_of_theseus.lexical.lexical_scores`' `word_retention` exactly. It also produces a sacrebleu check of the BLEU toy pair, the roberta-large layer-17 cosine matrix **including the ⟨s⟩ ⟨/s⟩ markers** (so the slide's P, R and F1 equal `bert_score.score`; the word-only values are kept too), and a spaCy parse.
- The 3-D cloud of the archived PCA slides is not data: `data/illustrative_cloud.ts` draws 60 synthetic documents from a seeded correlated normal. The PCA on the second of them (standardisation, correlation matrix, Jacobi eigenvectors, projections) is computed from those points in `utils/geom3d.ts`.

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
- The 3-D slides (archived PCA slides) tween numbers in a `reactive` state object instead of DOM properties (`tl.to(S, { yaw: …, std: 1 })`); Vue re-projects the scene from that state on every frame, so seeking and reversing work the same way.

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

Both use the installed Google Chrome through `playwright-core` (no browser download; set `CHROME=` to override). Last run (refinement pass): 107 states rendered with no console errors and no canvas overflow; the overlap check reports only bounding-box false positives (rotated matrix labels on slides 5 and 11, a wrapped inline phrase on slide 9, the large counter on slide 1). 127 keyboard-navigated states on the 13 changed slides matched the direct loads (worst mean pixel difference 0.72/255). The built `dist/` makes no external network requests. Visual polish pass (2026-12-09, 23 slides): 96 states rendered with no console errors and no canvas overflow and inspected by eye at 1280 × 720 (the overlap checker flags only slides 1 and 12, where the boxes of a large numeral and of wrapped inline spans touch but the text does not); every on-screen number identical to the previous checkpoint (footers excluded); no file paths or internal identifiers on any slide; 149 keyboard-navigated states on 19 animated slides matched the direct loads (mean 0.01/255).

## Layout

```
slides.md                   deck: frontmatter per slide + speaker notes with timing
layouts/stage.vue           kicker, heading, evidence badge, source line, section progress
components/{intro,rq1,rq2,rq3,degreezero,multilingual,core}/   one component per animated slide (+ Tex, legends, supplementary charts; degreezero/ = Part II; multilingual/ and the supplementary charts are not in the active deck)
pages/                      slides imported with src: (Part II)
archive/                    slides taken out of the active deck (translation/, supplementary/, collective-conclusion/), each with restore instructions
composables/useStepTimeline.ts   click ↔ GSAP timeline bridge
data/                       results.json, translation.json (not used by the deck), examples.json, pca_rq3.json, fingerprint_example.json, chain_candidates.json, illustrative_cloud.ts, manual/, sources/ (validated RQ3 snapshots), index.ts
scripts/                    build_data.py, compute_pca.py, find_chain_example.py, build_examples.py, check_render.mjs, check_reverse.mjs
styles/, theme/, utils/ (chart.ts, geom3d.ts), uno.config.ts, public/favicon.svg
PRESENTATION_WALKTHROUGH.md click-by-click description of the implemented deck
```
