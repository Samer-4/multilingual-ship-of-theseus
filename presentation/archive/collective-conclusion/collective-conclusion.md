---
section: Conclusion
bare: true
clicks: 4
source: 'Concepts from Part I (slides 4, 7, 10) and Part II (Shushruth Vijay Kallutla) · no scores compared across the two investigations · compass angle illustrative'
---

<CollectiveConclusion />

<!--
⏱ 0:35 · cumulative 12:55 (after Part II)

Two investigations, one ship.
[click] Replace every plank, every word, and the shape can hold: in Part I, much of the meaning survived paraphrasing.
[click] But the flag changed: the author's signature faded, and the paraphraser's appeared.
[click] Part II adds a compass: do the claims still agree with the original? Keeping the author's signal didn't mean keeping the claims.
[click] Meaning, identity and fidelity can come apart. If a document keeps its meaning but loses its author, is it still the same document? And if it keeps its author, but not its claims? Thank you.

Q&A (concepts only; no scores are compared across the two investigations, and nothing here says which rewriting keeps the claims better):
- Meaning, Part I (Sam, RQ1): after three paraphrases, sentence-embedding similarity (MPNet) still keeps 0.68–0.86 of the way from an unrelated text to the original.
- Identity, Part I: source attribution falls from macro-F1 0.70 on the originals to 0.26–0.46 at T3 (Sam, RQ2), and the paraphraser itself is identified at macro-F1 0.84 → 0.90 (RQ3, character n-grams, full corpus).
- Fidelity, Part II (Shushruth): each back-translated sentence is checked against the ORIGINAL with an NLI judge, so this is consistency with the original, not real-world truth. Within a text, how much author signal a round trip kept is essentially uncorrelated with how often the original contradicts it (r = −0.04 across a text's eight round trips; −0.01 within Spanish, 0.00 within Chinese), and the round trip that kept the most author signal (NLLB via Spanish) was contradicted more often than Qwen via Spanish. Source: PR #2, Shushruth/results/theseus_summary.json (Y_within_text, D2_closed_set, G6_added_contradicted_omitted).
- The needle's angle is illustrative.
-->
