# Archived walkthrough section (former slide 24, collective conclusion)

Verbatim from PRESENTATION_WALKTHROUGH.md before the slide was archived on 2026-12-08.

## 24 · Is it still the same document? (collective conclusion)

- **Section:** Conclusion · **Time:** 0:35 (12:55) · **Clicks:** 4 · **File:** `pages/collective-conclusion.md`, component `finale/CollectiveConclusion`
- **Initially visible:** the original ship of slide 1, exactly as it was (same place, the 42 dark original planks, ivory sail and flag, waves). Left: "CONCLUSION · BOTH INVESTIGATIONS", *Is it still the same document?*, "Three things a rewrite can keep, or lose".

| Click | What happens |
|---|---|
| 1 | Row "MEANING · what it communicates · PART I" / *The shape can hold.* Every plank drops away and is replaced by new wood, then a gold outline traces the hull: the shape holds although every plank (word) is new. |
| 2 | Row "IDENTITY · whose signature it carries · PART I" / *The flag can change.* The ivory flag comes down; the gold fingerprint flag of the Part I conclusion goes up. The hull is unchanged. |
| 3 | Row "FIDELITY · do its claims still agree with the original? · PART II" / *The heading can drift.* A compass appears on the sail, its needle on a gold bearing mark (the original's heading); the needle then swings off the bearing (a red arc marks the drift) while flag and hull stay exactly as they are. |
| 4 | The heading dims; hull, flag and compass glow together. The takeaway appears and stays: *"Meaning, identity and fidelity can come apart."* / "Preserving one does not guarantee the others." |

- **Rationale:** the planks are the words and style (what both investigations replace); the hull's shape is meaning; the flag is identity; the compass heading, set by the original, is fidelity. Steps 1–2 restate Part I in one image (meaning held while identity changed); step 3 adds Part II's question and shows the one thing his data separates: fidelity moving while identity does not. Step 4 puts the three side by side without ranking them. The closing question is spoken, not shown: *"If a document keeps its meaning but loses its author, is it still the same document? And if it keeps its author, but not its claims?"*
- **Support:** Part I: meaning (Sam, RQ1: MPNet keeps 0.68–0.86 of the way from an unrelated text to the original after three paraphrases), identity (RQ2: source macro-F1 0.70 → 0.26–0.46; RQ3: paraphraser identified at 0.84 → 0.90). Part II (Shushruth, PR #2, `Shushruth/results/theseus_summary.json`): fidelity is checked sentence by sentence against the original with an NLI judge; within a text, author signal kept and contradiction are uncorrelated (r = −0.04; −0.01 within Spanish, 0.00 within Chinese), and the round trip that kept the most author signal (NLLB via Spanish) was contradicted more often than Qwen via Spanish. These numbers stay in the speaker notes.
- **Caveats:** concepts only: no score from one investigation is compared with the other, and nothing says that translation destroys fidelity or that paraphrasing preserves it. "Fidelity" means consistency with the original, not real-world truth. The needle's angle is illustrative. The ship geometry is shared with slide 1 through `components/finale/shipGeometry.ts` (a copy; `intro/ShipScene.vue` is unchanged).
- **Transition:** end of talk; "Thank you". (No supplementary slides follow in the active deck.)
