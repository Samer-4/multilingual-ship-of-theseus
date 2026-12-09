# Archived: translation material formerly in the RQ3 section

The final team structure keeps the two pathways in separate parts of the talk: **Part I** (paraphrasing: intro,
RQ1–RQ3, the ship conclusion) and **Part II** (translation and truth), which Shushruth Vijay Kallutla contributes
through his own pull request. So the translation slides that had been added to our RQ3 section were taken out of the
active deck on 2026-12-08. Nothing was deleted: the research files, the result snapshots and the data pipeline stay
in place and still run.

| Archived here | What it was |
|---|---|
| `TranslatorFingerprints.vue` | RQ3 slide "Do translation models leave fingerprints too?": our EN → ES → EN round trips (Samer/results/rq3) and, in a separate panel, Shushruth's translator/pivot identification (PR #2, raw accuracy) |
| `SuppTranslatorId.vue` | Supplementary slide "How the 4 × 2 translator experiment was scored" |
| `removed-slides.md` | The verbatim `slides.md` blocks (frontmatter + notes) of those two slides and of the two proposed forward-translation slides (`multilingual/CrossLingualFlow`, `multilingual/CrossLingualDesign`, which stay in `components/multilingual/`) |

Still in place and working (not used by the active deck):

- `scripts/build_translation_data.py` → `data/translation.json` (`npm run data:translation`, 75 checks): our round
  trips and Shushruth's `C_identification`, kept apart from the paraphrase data.
- `scripts/sync_shushruth_sources.py` → `data/sources/rq3_translation_shushruth/` (`npm run sync:shushruth`): a
  byte-identical snapshot of `Shushruth/results/theseus_summary.json` from PR #2 with its manifest.
- `data/manual/multilingual_extension.json` (still copied into `results.json → multilingual` by `build_data.py`).

## Restoring a slide

1. Move the component back: `git mv archive/translation/TranslatorFingerprints.vue components/rq3/` (its `./repr`
   import expects `components/rq3/`; `SuppTranslatorId.vue` likewise).
2. Re-export the data in `data/index.ts`:
   ```ts
   import translationJson from './translation.json'
   export const translation = translationJson as any
   export const rq3Translation = translation.round_trip as any
   export const shushruth = translation.shushruth as any
   ```
3. Paste the slide's block from `removed-slides.md` back into `slides.md` and update slide numbers and timings.
