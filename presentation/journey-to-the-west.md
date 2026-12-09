---
theme: default
title: The Journey to the West · who writes the ship after the round trip?
info: |
  CS 6120 (Northeastern) · Multilingual Ship of Theseus · round-trip translation part (Shushruth Vijay Kallutla).
  Separate draft deck: run with `npm run dev:jttw`. Numbers come from data/degree_zero.json
  (scripts/build_degree_zero.py ← Shushruth/results/).
author: Shushruth Vijay Kallutla
favicon: /favicon.svg
colorSchema: dark
canvasWidth: 1280
aspectRatio: 16/9
defaults:
  layout: stage
layout: stage
transition: fade
fonts:
  provider: none
  sans: Inter Variable
  serif: Source Serif 4 Variable
  mono: JetBrains Mono Variable
drawings:
  persist: false
duration: 8min
timer: countdown
bare: true
section: Multilingual
source: 'Shushruth/results/theseus_summary.json · Shushruth/results/report_extras.json'
---

<div class="dz-title">
  <div class="kick">Multilingual Ship of Theseus · round-trip translation</div>
  <h1>The Journey to the West</h1>
  <h2>Who writes the ship after the round trip?</h2>
  <p class="who">Shushruth Vijay Kallutla</p>
  <p class="what">3,047 XSum texts · 7 authors · 4 translators × 2 pivot languages</p>
</div>

<style>
.dz-title { position: absolute; left: 96px; top: 150px; right: 96px; }
.dz-title .kick { font-size: 14px; letter-spacing: .16em; text-transform: uppercase; color: var(--ink3); }
.dz-title h1 { font-size: 72px; line-height: 1.15; margin: 12px 0 14px; color: var(--gold) !important; }
.dz-title h2 { font-size: 34px; margin: 6px 0 40px; color: var(--ink) !important; }
.dz-title .who { font-size: 20px; color: var(--ink); margin: 0; }
.dz-title .what { font-size: 16px; color: var(--ink2); margin: 6px 0 0; }
</style>

<!--
⏱ 0:15

The paraphrase half of our project asked how much of a text survives being rewritten in English. My half sends the same texts out of English and back again, and asks a different question.
-->

---
section: Multilingual
kicker: Motivation
heading: The journey for truth
source: 'Images: Xuanzang, 14th-c. hanging scroll, Tokyo National Museum (public domain) · Journey to the West, Shidetang Hall edition, Jinling 1592, National Palace Museum (public domain) · Black Myth: Wukong © Game Science (low-res, for commentary)'
---

<div class="jw">
  <img class="monk" src="/jttw/xuanzang.jpg" alt="Xuanzang carrying sutras on his journey, 14th-century scroll" />
  <div class="monk-cap">
    <div class="name">Xuanzang <span>玄奘</span></div>
    <div class="dates">602–664</div>
    <p>The Chinese translations of the sutras he studied were incomplete and <b>contradicted each other</b>.</p>
    <p>So in 629, against an imperial ban, he walked to India to find the originals, and came back in 645 with 657 texts.</p>
    <p class="rule">He spent his last 19 years translating them: checking every version against its source.</p>
  </div>
  <div class="retell">
    <figure v-click>
      <img src="/jttw/novel-1592.jpg" alt="Woodblock pages of the 1592 Shidetang edition of Journey to the West" />
      <figcaption><b>1592 · the novel</b><br>西遊記: the pilgrimage becomes an epic quest to fetch the true scriptures (取經)</figcaption>
    </figure>
    <figure v-click>
      <img src="/jttw/black-myth-wukong.jpg" alt="Black Myth: Wukong cover art" />
      <figcaption><b>2024 · Black Myth: Wukong</b><br>the quest is still being retold 1,400 years later</figcaption>
    </figure>
  </div>
  <p class="take" v-click>Xuanzang went west because the translations disagreed, and settled it against the source. We send a text through another language and check what comes back against its original. <span>Is what returns still true?</span></p>
</div>

<style>
.jw { position: absolute; inset: 0 64px 0 64px; }
.jw .monk { position: absolute; left: 0; top: -8px; height: 520px; border-radius: 4px; box-shadow: 0 0 0 1px var(--rule); }
.jw .monk-cap { position: absolute; left: 258px; top: 0; width: 250px; }
.jw .name { font-family: var(--serif); font-size: 32px; color: var(--gold); line-height: 1.1; }
.jw .name span { font-size: 26px; color: var(--ivory); margin-left: 6px; }
.jw .dates { font-size: 14px; color: var(--ink3); margin: 2px 0 12px; }
.jw .monk-cap p { font-size: 15.5px; line-height: 1.4; color: var(--ink2); margin: 0 0 10px; }
.jw .monk-cap p.rule { color: var(--ink); border-left: 2px solid var(--gold); padding-left: 10px; margin-top: 16px; }
.jw .monk-cap b { color: var(--gold); font-weight: 600; }
.jw .retell { position: absolute; left: 540px; right: 0; top: 0; display: flex; gap: 26px; align-items: flex-start; }
.jw figure { margin: 0; flex: 0 0 auto; }
.jw .retell { gap: 36px; }
.jw figure img { height: 290px; display: block; border-radius: 4px; box-shadow: 0 0 0 1px var(--rule); }
.jw figure:nth-child(1) { width: 329px; }
.jw figure:nth-child(2) { width: 193px; }
.jw figcaption { font-size: 13px; line-height: 1.35; color: var(--ink2); margin-top: 10px; }
.jw figcaption b { color: var(--ink); font-weight: 600; }
.jw .take { position: absolute; left: 540px; right: 0; top: 400px; font-family: var(--serif); font-size: 21px; line-height: 1.35; color: var(--ink); margin: 0; }
.jw .take span { display: block; color: var(--gold); margin-top: 8px; }
</style>

<!--
⏱ 0:40

In the 620s a young monk in China, Xuanzang, had a problem: the Chinese translations of the Buddhist texts he was studying were incomplete, and they contradicted each other. There was no way to settle which was right from inside Chinese. So in 629, against an imperial ban on travel, he walked west to India to find the originals. He came back sixteen years later with 657 texts and spent the rest of his life translating them, checking each one against its source.

[click] His pilgrimage became one of the great novels of Chinese literature: the quest to fetch the true scriptures.

[click] And it's still being retold, 1,400 years later.

[click] That's the motivation for this half of the project. Xuanzang went west because the translations disagreed, and settled it against the source. We do the same in miniature: send a text out through another language, bring it back, and check what returns against the original. Not "is it still the same author's", but "is it still true?"
-->

---
section: Multilingual
kicker: The question
heading: Not “who is the author?” but “is it still true?”
source: 'Vedāntaparibhāṣā, chapter on testimony (āgama) · working translation from the write-up'
---

<div class="dz-frame">
  <div class="col ask">
    <div class="lab">Tripto et al. ask</div>
    <p class="big">Is the rewrite still traceable to its <span class="ivory">author</span>?</p>
    <p class="small">Paraphrase erodes attribution; the rewriter partly becomes the author.</p>
  </div>
  <div class="col we">
    <div class="lab">We ask</div>
    <p class="big">Is what the rewrite asserts <span class="gold">contradicted</span> by the original?</p>
    <p class="small">Losing the author is expected: the text's “degree zero” (Barthes). Losing what it says is the failure.</p>
  </div>
  <blockquote>
    <p class="skt">यस्य वाक्यस्य तात्पर्यविषयीभूतसंसर्गो मानान्तरेण न बाध्यते, तद्वाक्यं प्रमाणम्।</p>
    <p class="iast">yasya vākyasya tātparyaviṣayībhūtasaṃsargo mānāntareṇa na bādhyate, tadvākyaṃ pramāṇam.</p>
    <p class="tr">A sentence is a valid means of knowledge when the relation it intends to assert is not sublated by another means of knowledge.</p>
    <p class="cite">Vedāntaparibhāṣā · the definition never mentions a speaker</p>
  </blockquote>
</div>

<style>
.dz-frame { position: absolute; left: 64px; right: 64px; top: 14px; display: grid; grid-template-columns: 1fr; gap: 16px; }
.dz-frame .ask { background: var(--ivory); border-radius: 10px; padding: 14px 24px 16px; }
.dz-frame .ask .lab { color: #6b5a3a; }
.dz-frame .ask .big { color: var(--bg); }
.dz-frame .ask .big .ivory { color: #9a6a00; font-weight: 600; }
.dz-frame .ask .small { color: #3a4458; }
.dz-frame .we { border: 2px solid var(--gold); border-radius: 10px; padding: 12px 22px 14px; }
.dz-frame .lab { font-size: 13px; letter-spacing: .14em; text-transform: uppercase; color: var(--ink3); }
.dz-frame .big { font-family: var(--serif); font-size: 26px; line-height: 1.25; margin: 6px 0; color: var(--ink); }
.dz-frame .small { font-size: 16px; color: var(--ink2); margin: 0; }
.dz-frame blockquote { border-left: 3px solid var(--gold); background: transparent; margin: 8px 0 0; padding: 4px 0 4px 22px; }
.dz-frame .skt { font-size: 22px; color: var(--ivory); margin: 0 0 2px; }
.dz-frame .iast { font-size: 14px; color: var(--ink2); margin: 0 0 10px; }
.dz-frame .tr { font-family: var(--serif); font-style: italic; font-size: 18px; color: var(--ink); margin: 0 0 6px; }
.dz-frame .cite { font-size: 13px; color: var(--ink3); margin: 0; }
</style>

<!--
⏱ 0:30

Tripto et al. judge a rewrite by identity: is it still its author's? I invert that. A round trip is supposed to strip the author away, so losing the author is the expected outcome. The failure is losing what the text says.

The criterion comes from the Vedānta account of testimony: a sentence is valid when what it asserts is not contradicted by another means of knowledge. It never mentions a speaker. So in this study, the "other means of knowledge" is the original, and "contradicted" is measured with sentence-level NLI.
-->

---
clicks: 3
section: Multilingual
kicker: The image
heading: The ring and the tower
source: 'Write-up §2.1 “The ring and the tower” · Derrida, “Des Tours de Babel”, trans. J. F. Graham, in Difference in Translation (Cornell UP, 1985), pp. 165–166, 200'
---

<DzRingTower />

<!--
⏱ 0:35

Two old dreams of language.

[click] The ring: Plato's forms, Solomon's seal. Derrida puts the promise exactly: "Translation promises a kingdom to the reconciliation of languages", a promise that "appeals to a language of the truth". Knowledge held whole, translation without remainder. Its AI form is the hope that models converge on one shared picture of the world.

[click] The tower: Babel, Marx, Derrida. For Derrida the tower "exhibits an incompletion, the impossibility of finishing": what the multiplicity of languages limits "is not only a 'true' translation" but any coherent construction. It's where the ring's promise meets material filters: whose text, whose labour, whose compute, whose design, and at the top the two grammars this study varies, the pivot language and the translator.

[click] Follow one text: it leaves the ring, enters the tower at the base, passes through every floor, and comes out at the top as T1, the artefact. The artefact carries both. The ring's part is what it asserts: names, numbers, who did what to whom. That must be kept. The tower's part is its signature: style, the translator's colouring. That may be let go. And the tower doesn't announce itself: a fluent sentence can be false, so we check it against a second means of knowledge, the original.
-->

---
clicks: 2
section: Multilingual
kicker: Design
heading: 'Two carpenters: translator and pivot'
source: 'Shushruth/notebooks/degree_zero_generate.ipynb · corpus: Tripto et al. 2024 (XSum, test split) · 3,047 × 8 = 24,376 round trips'
---

<DzDesign />

<!--
⏱ 0:30

[click] Each text goes out to a pivot language and back: T0, S1, T1. One free round trip, greedy decoding.

[click] Every one of four translators runs through both pivots: three 4B-class LLMs, Qwen, Gemma and Phi, and NLLB, a dedicated MT system that translates sentence by sentence. Spanish is close to English; Chinese is distant in script and structure. Because every translator crosses both pivots, the two effects can be separated. The corpus' own paraphrases of the same texts are the reference scale.
-->

---
clicks: 3
section: Multilingual
kicker: Identity · two grammars
heading: The author fades, the translator signs
source: 'BERT: fine-tuned bert-base-cased, trained on originals only, CIs ≤ ±0.02 (P2_attribution_f1) · open set: LR on 500 frequent words, cross-fitted translator and ChatGPT profiles (D3_open_set) · within-text ANOVA (A_variance_shares) · PERMANOVA systematic share (B2) · char 2–4-gram LR, 5 folds grouped by text (C_identification)'
---

<DzIdentity />

<!--
⏱ 0:55

[click] First, the traditional view. A BERT attributor trained on the originals scores 0.68 macro-F1 over the seven authors. After a Spanish round trip it keeps 0.44 to 0.59; NLLB, the dedicated MT system, erases least. Through Chinese it drops to 0.36–0.42, and every Chinese round trip is below every Spanish one. One ChatGPT paraphrase is worse than any round trip: 0.21.

[click] Now Tripto et al.'s alternative view: add the translator as a candidate author. In every cell the translator is named more often than the true author, 31–59% against 10–28%. NLLB through Spanish is the only cell where the author still competes; Qwen through Chinese names the translator six times as often as the author.

[click] Who does what? How much a text changes is almost entirely the pivot: 43% of the within-text variation, against 2% for the translator. Which way its style moves is mostly the translator: 52% of the systematic shift, against 30% for the pivot. And a classifier can recover either one from the output alone, with about the same reliability. Two grammars, two jobs.
-->

---
clicks: 3
section: Multilingual
kicker: Truth
heading: Round trips change what a text asserts
source: 'Sentence-level NLI vs the original (DeBERTa-v3-large MNLI-FEVER-ANLI-LingNLI-WANLI), 3,019 texts all cells share · CIs ≤ ±1 pt · report_extras.json'
---

<DzContradiction />

<!--
⏱ 0:35

[click] The judge flags 0.9% of sentences in a ChatGPT paraphrase: that's its floor. Through Spanish, 7–12% of back-translated sentences are contradicted by the original.

[click] Through Chinese, 14–30%. Embedding similarity, the paper's content measure, can't see this: a contradicted sentence can sit right next to its original in embedding space.

[click] Adding isn't what separates translators: they all add 4–8%, like ChatGPT. What separates them is whether the addition replaces the original. NLLB through Chinese is a second author: it omits 60% and shortens texts by a quarter.
-->

---
clicks: 4
section: Multilingual
kicker: Truth · where it breaks
heading: Names carry the Chinese excess
source: '600-text sample, sentences whose original contains a name (K_name_fate) · examples: curated_examples.md, pivot text (S1) from grid_generations.jsonl · Derrida, “Des Tours de Babel” (1985) and Of Grammatology (1967), paraphrased'
---

<DzNames />

<!--
⏱ 0:35

[click] Through Spanish, three quarters of names come back intact. Through Chinese, about a third are replaced by a different name.

[click] And substitution is what makes a sentence false: 55% of those are contradicted. Generalising a name or dropping it loses information but is rarely contradicted.

[click] Derrida, in "Des Tours de Babel", gives the reason names are where the tower writes over the ring. A proper name doesn't belong to a language the way its other words do, yet it has to cross into every language that speaks of its bearer. For a name, translation is at once necessary and impossible. The two pivots fail that double bind in opposite directions. Through Chinese the name crosses as sound, and the way back has to guess a spelling: the pivot wrote Lisa Walker correctly as 丽莎·沃克, Lì-shā Wò-kè, and it came back as Lisa Wook. All three of these broke coming back. Through Spanish the name is translated as if it were ordinary language: Chekhov's The Seagull is correctly La gaviota in Spanish, and comes back as The Gauntlet.

[click] In Of Grammatology he adds that there is no purely proper name: a name works only inside a system of classes and differences. The most damaging substitutions are exactly that: they keep the class and change the bearer. Corbyn becomes Starmer, still a Labour leader, and that one broke going out: the Chinese already had an invented name. Spurs becomes Real Madrid, still a football club, already in the Spanish. The model knows the slot better than its holder: when the bearer is lost, it fills the slot with the most probable member of the class, so the error reads as true. That's why substitution is contradicted 55% of the time through Chinese and generalisation only 17%: "the agency" says less, "Starmer" says something else. One caveat: the NLI judge also flags exonyms like "the Milvian Bridge", so it can't tell a translated name from a replaced one.
-->

---
clicks: 3
section: Multilingual
kicker: Identity vs truth
heading: Keeping the author is not keeping the truth
source: 'x: 7-author LR on 500 frequent words, share of the original’s above-chance accuracy kept (D2_closed_set) · y: contradicted sentences · r: within-text correlations across round trips (Y_within_text)'
---

<DzAuthorTruth />

<!--
⏱ 0:35

[click] Each point is a cell: how much author signal it keeps, against how often it's contradicted.

[click] The extremes disagree with identity as a proxy for truth. NLLB through Spanish keeps the most author but is contradicted more than Qwen. Qwen through Chinese erases the author most and is the least contradicted Chinese round trip.

[click] Within a text, across its eight round trips, author signal kept has essentially zero correlation with contradiction: r = −0.04. Content deviation does track it. Identity and truth are separate axes.
-->

---
clicks: 3
section: Multilingual
kicker: Steering
heading: Choosing without the original
source: 'Each T1 sentence scored by how many of the other 7 round trips entail it; the original is used only to evaluate (Z_selection, Z_auc) · 45,322 sentences, 600-text sample'
---

<DzSteering />

<!--
⏱ 0:35

Can the other grammars stand in for the original?

[click] An average translator, always using the best one (Qwen), and an oracle that sees the original and picks the least contradicted round trip per text.

[click] Instead, pick per text the round trip the other seven round trips agree with most, with no access to the original. It closes about half the gap from Qwen to the oracle in both pivots.

[click] And it's entailment that does it, not similarity: picking by embedding agreement is no better than always using Qwen. That makes cross-grammar consensus a candidate reward for training translators.
-->

---
section: Multilingual
kicker: Conclusion
heading: Let the author go; keep what was said
source: 'All numbers: data/degree_zero.json ← Shushruth/results/ (scripts/build_degree_zero.py, 22 consistency checks)'
---

<div class="dz-end">
  <ol>
    <li><b>The author survives in part.</b> Attribution keeps 65–87% of its F1 through Spanish, 53–61% through Chinese, and the translator is named more often than the author.</li>
    <li><b>Two grammars, two jobs.</b> The pivot sets how much a text changes; the translator sets the direction.</li>
    <li><b>Truth is a separate axis.</b> 7–12% of sentences are contradicted through Spanish, 14–30% through Chinese, mostly where a name or number is replaced.</li>
    <li><b>Consensus steers.</b> Choosing by what the other grammars agree on closes about half the gap to an oracle.</li>
  </ol>
  <p class="close">“The ring's promise survives as signal. The tower survives as signature.”</p>
  <p class="sub">Through Spanish the tower mostly signs; through Chinese it also rewrites, and names are replaced, not just restyled.</p>
  <p class="lim">Limits: one English NLI judge (a multilingual judge agrees on rates and rankings, only partly on sentences) · XSum only · 4B-class translators · BERT fine-tuned once.</p>
</div>

<style>
.dz-end { position: absolute; left: 64px; right: 96px; top: 30px; }
.dz-end ol { margin: 0; padding-left: 26px; font-size: 21px; line-height: 1.45; color: var(--ink2); }
.dz-end li { margin-bottom: 12px; }
.dz-end b { color: var(--ink); font-weight: 600; }
.dz-end .close { font-family: var(--serif); font-size: 26px; color: var(--gold); margin: 22px 0 6px; }
.dz-end .sub { font-size: 17px; color: var(--ink2); margin: 0 0 18px; }
.dz-end .lim { font-size: 14px; color: var(--ink3); margin: 0; }
</style>

<!--
⏱ 0:30

A round trip is a Ship of Theseus with two carpenters, and both leave a mark. The author survives in part and the translator takes over much of the rest. But that loss of identity isn't where the text fails. It fails where a name or number in a proposition is replaced, mostly through Chinese. And the agreement of several grammars, without the original, recovers half of what a perfect choice of translator could.

The ring's promise survives as signal; the tower survives as signature. A truthful round trip lets the tower's signature go and keeps the ring's content. And a reward built from what every grammar agrees on is an attempt to recover the ring from inside the tower.
-->
