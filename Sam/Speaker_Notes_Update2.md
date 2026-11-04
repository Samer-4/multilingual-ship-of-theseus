# Speaker notes: Project Update 2, slides 1–6 (Sam)

Deck: `CS6120_Project_Update_2 - Sam Updates.pdf`, pages 1–6. About 4 minutes in total. Pages 4 and 6 build on the slides before them (03/19 shows a table then a chart; 04/19 shows the curves then a heatmap), so each pair is one continuous script.

---

## Slide 1: Title (~15 s)

> We're looking at what survives when a text is rewritten over and over, like the Ship of Theseus replacing planks. Today we compare two ways of rewriting. One is English-only paraphrasing. The other is round-trip translation, English to Spanish and back. I'll start with the English baseline, which everything else is compared against.

## Slide 2: English reproduction (~35 s)

> First we reproduced the English rewriting baseline from the Ship of Theseus corpus. It covers seven datasets in different genres, from Reddit debates to news to Yelp reviews.
>
> Each original, T0, is paraphrased three times in a row. Each round rewrites the previous round's output, which gives T1, T2 and T3. We do this separately for four paraphrasers: ChatGPT, PaLM, Dipper and Pegasus.
>
> We keep only originals that every paraphraser completed through all three rounds. That leaves 16,682 originals from about 3,000 articles. All our statistics treat the article as the unit, so confidence intervals and train/test splits never break an article apart.

## Slide 3: RQ1 table (~45 s)

> Every number here is on what we call the *retained scale*. 1 means identical to the original. 0 means no closer than an unrelated original from the same dataset. So 0.5 means the rewrite kept half the similarity it could have kept.
>
> Reading left to right, from exact wording to meaning: after three rounds, wording is mostly gone. BLEU is between 0.07 and 0.31. But meaning largely survives: MPNet is 0.68 to 0.86. Style falls in between.
>
> Among the paraphrasers, PaLM preserves the most on BERTScore and style, and Dipper changes the most. ChatGPT is interesting: it rewrites the wording heavily, with a BLEU of 0.17, yet keeps meaning as well as PaLM. It says the same thing in its own words.

## Slide 4: RQ1 curves (~35 s)

> These are the same metrics shown round by round. The pattern is the same in every panel: most of the change happens in the first round. 71 to 90 percent of the total loss at T3 has already happened at T1, and later rounds flatten out.
>
> Notice how flat MPNet is compared with BLEU. That's why we report several metrics: embedding similarity squeezes the differences together, while the lexical metrics pull the paraphrasers apart.

## Slide 5: RQ2 curves (~50 s)

> RQ2 asks a different question: after rewriting, can we still tell who wrote the original?
>
> Every original has a source label: a human, or one of six AI generator families. We train a classifier on originals only, then test it on rewrites of articles it never saw. Chance is one in seven, the dotted line.
>
> The boxed panel is our main model, which uses character n-grams. On originals it reaches 0.70. After three paraphrases, Pegasus keeps the most at 0.46, then PaLM at 0.37, Dipper at 0.30 and ChatGPT at 0.26.
>
> The last panel is a control that sees only text length. For Dipper, the text models do no better than length alone by T3. So most of what survives Dipper is just how long the text is.

## Slide 6: RQ2 by dataset (~40 s)

> To compare across settings, we use *retained attribution*. It's how much of the original's identifiability is left: 1 is as identifiable as the original, 0 is a coin flip among the seven sources.
>
> Broken down by dataset, the ranking holds in every one: Pegasus retains the most and ChatGPT among the least. On eli5, ChatGPT gets down to 0.08, almost chance. Pooled, Pegasus keeps 56 percent of the source signal and ChatGPT 21 percent.
>
> So English paraphrasing erases much of where a text came from, and ChatGPT erases the most. Next we ask whether going through Spanish behaves differently.

---

## Q&A cheat sheet

| Likely question | Short answer |
|---|---|
| Why is T0 only 0.70? | It's a 7-way task, on unseen articles, with a deliberately simple model. Length alone already gets 0.42. |
| Why does this differ from XSum's 0.47? | Training size. The full corpus trains on about 1,200–2,600 originals per dataset; matched XSum has about 160. |
| Why char n-grams? | Fixed in advance by Samer's protocol and standard for attribution. Word and stylometric models give the same ranking. |
| Is ChatGPT just noisy? | No. 55% of its rewrites of non-OpenAI texts are predicted as OpenAI. It relabels texts toward its own family. |
| What's "opening removed"? | The LLM texts start with the human article's first ~30 words. That shared opening carries no source signal, so it's removed. |
| How is retained attribution computed? | (F1 at Tk − 1/7) / (F1 at T0 − 1/7). Pegasus: (0.46 − 0.14) / (0.70 − 0.14) ≈ 0.56. |

## Slide fixes before presenting

1. **Slide 2:** "2,996 distinct source articles". Since "source" means the generator, say "2,996 distinct articles".
2. **Slide 5:** the title is missing a space ("RQ2| Can we…"); slide 6 has it right ("RQ2 | Can we…").
3. **Slides 5–6:** the PDF's text layer still holds the old bar chart ("Original T0 0.70 … retains 28%") underneath the figure. Check that it doesn't show through if the figure animates in.

## Where the numbers come from

- Slides 3–4: `results/sot_analysis/decay_curves.{png,csv}`; see `RQ1_SOT_Results.md` §1 and §4.
- Slides 5–6: `results/rq2_attribution/full_scores.csv` (rows `dataset = all`, `ablation = opening_removed`), `full_attribution_curves.png`, `full_retained_by_dataset.png`; see `RQ2_SOT_Results.md` §2.
