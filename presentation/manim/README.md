# Presentation animations (paraphrase part: RQ1-RQ3)

Manim Community scenes for the final presentation. Rendered 1080p60 videos are in `renders/`.

| Video | Section | What it shows | Length |
|---|---|---|---|
| `ParaphraseChain.mp4` | RQ1 opener | One XSum text (xsum-4788, human source) through ChatGPT, PaLM, Dipper and Pegasus, T0 to T3. Original words stay black, new words take the paraphraser's colour, deleted words flash red. Ends with call-outs on the fact drift. | 21 s |
| `PlanksVsHull.mp4` | RQ1 | Content-word retention vs sentence meaning (MPNet), retained scale, all 7 datasets; round 1 highlighted. | 14 s |
| `StyleFamilies.mp4` | RQ1 | Style-family heatmap decays from T0 (all 1) to T3, family by family: punctuation goes first, character patterns last. | 11 s |
| `SourceFades.mp4` | RQ2 | Source attribution (char n-grams, opening removed) from 0.70 at T0 to T3 per paraphraser, then the OpenAI takeover: 100 non-OpenAI texts, 4 vs 55 predicted as OpenAI. | 24 s |
| `Fingerprint.mp4` | RQ3 | Held-out paraphrases in a 2-D LDA projection of character n-grams, moving T1 to T3 as the clusters separate, with the classifier score; then pooled scores by feature set. | 18 s |

The "original words left" counter in `ParaphraseChain` counts surviving T0 tokens in this one example. It is an illustration, not the content-word retention metric of `PlanksVsHull`. The scatter in `Fingerprint` is an illustration too (LDA fitted on 1,500 training articles, 220 held-out documents shown); the scores on screen come from `results/rq3_fingerprints/`.

## Rebuild

```bash
# once: a separate venv for Manim (needs cairo, pango and ffmpeg from Homebrew)
python3 -m venv ~/.venvs/manim && ~/.venvs/manim/bin/pip install manim pandas pyarrow scikit-learn

cd Sam
~/.venvs/manim/bin/python presentation/prepare_data.py     # -> presentation/data/anim_data.json (~8 min)
cd presentation
~/.venvs/manim/bin/manim -qh scenes.py ParaphraseChain     # -ql for a quick 480p preview
```

Colours match the paper figures (ChatGPT blue, PaLM orange, Dipper green, Pegasus yellow). Change `config.background_color`, `FONT` or the palette at the top of `scenes.py`.
