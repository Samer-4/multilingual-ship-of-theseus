# Archived: the collective conclusion (former slide 24)

"Is it still the same document?": the intro's ship read as meaning (hull), identity (flag) and fidelity (compass),
shown after Part II. Removed from the active deck on 2026-12-08 at the team's request; the deck now ends on
Shushruth's Part II conclusion (slide 23). Nothing was deleted.

| File | What |
|---|---|
| `collective-conclusion.md` | the slide page (frontmatter, component tag, speaker notes with the supporting numbers) |
| `CollectiveConclusion.vue` | its component (4 clicks) |
| `shipGeometry.ts` | the intro ship's geometry, shared by the component (a copy; `components/intro/ShipScene.vue` is unchanged) |
| `slides-block.md` | the `src:` block that imported it at the end of `slides.md` |
| `walkthrough-section.md` | its click-by-click walkthrough section |

## Restoring

1. `git mv archive/collective-conclusion/collective-conclusion.md pages/` and move `CollectiveConclusion.vue` and
   `shipGeometry.ts` together into `components/finale/` (their relative imports resolve from there).
2. Append `slides-block.md` to the end of `slides.md`.
3. Add `'Conclusion'` back to `SECTIONS` in `theme/tokens.ts` (the slide's `section`), and update timing, the
   walkthrough, the README and `package.json → check:reverse` (slide 24).
