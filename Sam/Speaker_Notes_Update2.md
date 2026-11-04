# Speaker notes: Project Update 2, slides 1–6 (Sam)

Deck: `CS6120_Project_Update_2 - Sam Updates.pdf`, pages 1–6. **2.5 minutes in total (about 360 words): about 70 s for setup and RQ1, 80 s for RQ2.** Pages 4 and 6 build on the slides before them (03/19 shows a table then a chart; 04/19 shows the curves then a heatmap), so each pair is one continuous script.

| Slide | Time |
|---|---|
| 1 Title | ~8 s |
| 2 English reproduction | ~20 s |
| 3 RQ1 table | ~25 s |
| 4 RQ1 curves | ~10 s |
| **5 RQ2 curves** | **~45 s** |
| **6 RQ2 by dataset** | **~45 s** |

---

## Slide 1: Title (~8 s)

> Our project asks what survives when a text is rewritten again and again: English paraphrasing versus round-trip translation through Spanish. I'll cover the English baseline.

## Slide 2: English reproduction (~20 s)

> We reproduced the Ship of Theseus baseline: seven datasets, with each original paraphrased three times in a row by ChatGPT, PaLM, Dipper and Pegasus. We keep the 16,682 originals that every paraphraser completed, from about 3,000 articles, and treat the article as the statistical unit.

## Slide 3: RQ1 table (~25 s)

> Scores are on a retained scale: 1 is identical to the original, 0 is no closer than an unrelated text. After three rounds, wording is mostly gone, with BLEU at 0.07 to 0.31, but meaning survives, with MPNet at 0.68 to 0.86. Style is in between. PaLM preserves the most, Dipper the least.

## Slide 4: RQ1 curves (~10 s)

> Round by round, most of the change happens in round one: 71 to 90 percent of the T3 loss is already there at T1.

## Slide 5: RQ2 curves (~45 s)

> RQ2 asks whether we can still tell where a text came from. Each original has a source: a human, or one of six AI generator families. We train a classifier on originals only and test it on rewrites of articles it never saw. Chance is one in seven.
>
> On originals, the boxed character n-gram model reaches 0.70. After three paraphrases, Pegasus keeps 0.46, PaLM 0.37, Dipper 0.30 and ChatGPT 0.26. Most of the drop is in round one, but it keeps falling through T3, and the word and stylometric models give the same ranking.
>
> The last panel is a length-only control. For Dipper, the text models do no better than length, so what survives Dipper is mostly how long the text is.

## Slide 6: RQ2 by dataset (~45 s)

Point at the **cmv / ChatGPT** cell (top left, 0.17), then **cmv / Pegasus** (top right, 0.67). Exact values from `full_scores.csv`: cmv T0 F1 0.770, Pegasus T3 0.560, ChatGPT T3 0.248; (0.560 − 0.143) / (0.770 − 0.143) = 0.665 and (0.248 − 0.143) / 0.627 = 0.168.

> Each cell is one dataset and one paraphraser. The row cmv, column ChatGPT means: take the cmv texts, rewrite each one three times with ChatGPT, and ask the classifier who wrote the original. It keeps 0.17, so 17 percent, of the ability it had on the unrewritten originals.
>
> Where 0.17 comes from: on cmv originals the classifier scores 0.77. Chance is 0.14, so 0.63 is real signal. On ChatGPT's third rewrites it scores 0.25, only 0.10 above chance. 0.10 out of 0.63 is 0.17. In the same row, Pegasus keeps 0.67.
>
> That ranking holds in every dataset, down to 0.08 for ChatGPT on eli5. And ChatGPT isn't just noisy: 55 percent of its rewrites of non-OpenAI texts get labelled OpenAI. Next: does going through Spanish behave differently?

---

## Q&A cheat sheet

| Likely question | Short answer |
|---|---|
| Why is T0 only 0.70? | It's a 7-way task, on unseen articles, with a deliberately simple model. Length alone already gets 0.42. |
| Why does this differ from XSum's 0.47? | Training size. The full corpus trains on about 1,200–2,600 originals per dataset; matched XSum has about 160. |
| Why char n-grams? | Fixed in advance by Samer's protocol and standard for attribution. Word and stylometric models give the same ranking. |
| Where does the 55% come from? | Char n-grams at T3, counting only texts whose true source is not OpenAI. Originals: 4%. Range across datasets: 33% (yelp) to 74% (eli5). |
| What's "opening removed"? | The LLM texts start with the human article's first ~30 words. That shared opening carries no source signal, so it's removed. |
| How is retained attribution computed? | (F1 at Tk − 1/7) / (F1 at T0 − 1/7). Pegasus: (0.46 − 0.14) / (0.70 − 0.14) ≈ 0.56. |
| Which model keeps the most after paraphrase? | Word n-grams (Pegasus T3 0.50). Stylometric loses the most (Dipper T3 0.19, near chance). |

## Slide fixes before presenting

1. **Slide 2:** "2,996 distinct source articles". Since "source" means the generator, say "2,996 distinct articles".
2. **Slide 5:** the title is missing a space ("RQ2| Can we…"); slide 6 has it right ("RQ2 | Can we…").
3. **Slides 5–6:** the PDF's text layer still holds the old bar chart ("Original T0 0.70 … retains 28%") underneath the figure. Check that it doesn't show through if the figure animates in.

## Where the numbers come from

- Slides 3–4: `results/sot_analysis/decay_curves.{png,csv}`; see `RQ1_SOT_Results.md` §1 and §4.
- Slides 5–6: `results/rq2_attribution/full_scores.csv` (rows `dataset = all`, `ablation = opening_removed`), `full_attribution_curves.png`, `full_retained_by_dataset.png`; see `RQ2_SOT_Results.md` §2.
- ChatGPT takeover (55%): `results/rq2_attribution/full_rewriter_takeover.csv`; see `RQ2_SOT_Results.md` §4.
