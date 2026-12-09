<script setup lang="ts">
// RQ3 slide A: how the paraphraser is identified (full corpus). Rewritten texts only -> four separate representations
// -> article-grouped folds -> one multinomial logistic regression per representation -> probabilities, highest wins.
// Counts and settings come from results.json (rq3_full.cohort / rq3_full.protocol). The document cards, the 10
// article blocks and the probability bars are ILLUSTRATIVE (the cached predictions hold labels, not probabilities).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { countTo, useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { rq3Full } from '../../data'
import { REPR } from './repr'

const root = ref<SVGSVGElement>()
const co = rq3Full.cohort
const pr = rq3Full.protocol
const RY = (i: number) => 64 + i * 84 // row top (cards, lanes, classifiers)
const RH = 64
const COUNTS = [
  { v: co.n_originals, l: 'original documents' },
  { v: co.n_articles, l: 'article groups' },
  { v: co.n_texts, l: 'rewritten texts' },
  { v: co.n_datasets, l: 'datasets' },
  { v: 4, l: 'paraphrasers' },
  { v: 3, l: 'rewriting rounds' },
]
const LANE_TXT: Record<string, [string, string]> = {
  tfidf_char: [`TF-IDF of character ${pr.char.ngram[0]}–${pr.char.ngram[1]}-grams`, '“ the”, “e d”, “dog ”, …'],
  tfidf_word: [`TF-IDF of word ${pr.word.ngram[0]}–${pr.word.ngram[1]}-grams`, '“the”, “the dog”, “dog ran”, …'],
  stylometric: [`${pr.stylometric.n_features} rates per text`, 'POS, dependencies, function words, …'],
  length_only: [`${pr.length.features.length} length numbers`, 'word and sentence counts and lengths'],
}
// 10 illustrative article blocks: 8 go to the training folds, 2 are held out (one fold)
const ART = Array.from({ length: 10 }, (_, a) => a)
const held = new Set([2, 7])
const startPos = (a: number) => [614 + (a % 5) * 48, 150 + Math.floor(a / 5) * 46]
const endPos = (a: number) => {
  if (held.has(a)) return [658 + [...held].indexOf(a) * 70, 338]
  const k = ART.filter(x => !held.has(x)).indexOf(a)
  return [624 + (k % 4) * 58, 118 + Math.floor(k / 4) * 50]
}
// illustrative output for one held-out Dipper rewrite; the length-only control is less sure and here wrong
const PROBS: Record<string, number[]> = {
  tfidf_char: [0.08, 0.11, 0.73, 0.08], tfidf_word: [0.1, 0.14, 0.64, 0.12],
  stylometric: [0.12, 0.17, 0.55, 0.16], length_only: [0.18, 0.24, 0.27, 0.31],
}
const argmax = (xs: number[]) => xs.indexOf(Math.max(...xs))

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  // 1 rewritten texts
  tl.to(q('.card'), { opacity: 1, x: 0, duration: 0.6, stagger: 0.1, ease: 'power3.out' }, 's0')
  tl.to(q('.c-note'), { opacity: 1, duration: 0.5 }, 's0+=0.5')
  tl.addLabel('s1')
  // 2 scale
  tl.to(q('.cnt'), { opacity: 1, y: 0, duration: 0.5, stagger: 0.08 }, 's1')
  q('.cnt-v').forEach((el, i) => countTo(tl, el, COUNTS[i].v, { at: `s1+=${0.1 + i * 0.08}`, duration: 1.0 }))
  tl.addLabel('s2')
  // 3 four separate representations
  tl.to(q('.fan'), { strokeDashoffset: 0, duration: 0.6, stagger: 0.06 }, 's2')
  tl.to(q('.lane'), { opacity: 1, x: 0, duration: 0.6, stagger: 0.1, ease: 'power3.out' }, 's2+=0.2')
  tl.to(q('.l-note'), { opacity: 1, duration: 0.4 }, 's2+=0.7')
  tl.addLabel('s3')
  // 4 article-grouped split
  tl.to(q('.split-frame'), { opacity: 1, duration: 0.4 }, 's3')
  tl.to(q('.l2s'), { strokeDashoffset: 0, duration: 0.5, stagger: 0.05 }, 's3')
  tl.to(q('.art'), { opacity: 1, duration: 0.3, stagger: 0.03 }, 's3+=0.1')
  ART.forEach((a) => {
    const [x0, y0] = startPos(a)
    const [x1, y1] = endPos(a)
    tl.to(q(`.art-${a}`), { x: x1 - x0, y: y1 - y0, duration: 0.9, ease: 'power3.inOut' }, `s3+=${0.6 + (held.has(a) ? 0 : 0.04 * a)}`)
  })
  tl.to(q('.zone'), { opacity: 1, duration: 0.4 }, 's3+=1.1')
  tl.to(q('.s-note'), { opacity: 1, duration: 0.4 }, 's3+=1.3')
  tl.addLabel('s4')
  // 5 one classifier per representation -> probabilities -> highest = prediction
  tl.to(q('.s2c'), { strokeDashoffset: 0, duration: 0.5, stagger: 0.05 }, 's4')
  tl.to(q('.clf'), { opacity: 1, duration: 0.4, stagger: 0.08 }, 's4+=0.2')
  tl.to(q('.pbar'), { scaleX: 1, duration: 0.6, stagger: 0.02, ease: 'power3.out' }, 's4+=0.5')
  tl.to(q('.p-title, .p-lab'), { opacity: 1, duration: 0.4 }, 's4+=0.5')
  tl.to(q('.pwin'), { opacity: 1, duration: 0.4, stagger: 0.06 }, 's4+=1.1')
  tl.to(q('.truth'), { opacity: 1, duration: 0.4 }, 's4+=1.2')
  tl.addLabel('s5')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.card, .lane'), { opacity: 0, x: -18 })
    gsap.set(q('.cnt'), { opacity: 0, y: 8 })
    gsap.set(q('.c-note, .l-note, .split-frame, .art, .zone, .s-note, .clf, .p-title, .p-lab, .pwin, .truth'), { opacity: 0 })
    gsap.set(q('.pbar'), { scaleX: 0, transformOrigin: '0% 50%' })
    q('.fan, .l2s, .s2c').forEach((p: any) => { const L = p.getTotalLength(); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- the question -->
    <text x="64" y="20" font-size="16" fill="#6f7d94">RQ2 asked: <tspan fill="#aab5c7">who wrote the original?</tspan></text>
    <text x="400" y="20" font-size="16" fill="#6f7d94">RQ3 asks: <tspan fill="#eef1f6" font-weight="600">which model rewrote the text?</tspan></text>

    <!-- column heads -->
    <text class="c-note" x="64" y="50" font-size="12.5" fill="#6f7d94">REWRITTEN TEXT (T1–T3)</text>
    <text class="l-note" x="300" y="50" font-size="12.5" fill="#6f7d94">THE FOUR RQ2 REPRESENTATIONS</text>
    <text class="s-note" x="604" y="50" font-size="12.5" fill="#6f7d94">SPLIT BY ARTICLE</text>
    <text class="p-title" x="900" y="50" font-size="12.5" fill="#6f7d94">ONE CLASSIFIER EACH · p(paraphraser | text)</text>

    <!-- 1 rewritten document cards (colour = true label, never shown to the model) -->
    <g :transform="`translate(64,${RY(i)})`" v-for="(p, i) in PARA_ORDER" :key="p"><g class="card">
      <rect width="196" :height="RH" rx="5" :fill="C.bg2" :stroke="C.rule" />
      <rect width="5" :height="RH" rx="2" :fill="PARAPHRASERS[p].color" />
      <path :d="markerPath(PARAPHRASERS[p].marker, 5)" :transform="`translate(20,16)`" :fill="PARAPHRASERS[p].color" />
      <text x="32" y="21" font-size="13" fill="#aab5c7">{{ PARAPHRASERS[p].label }} rewrite</text>
      <rect v-for="k in 3" :key="k" x="16" :y="28 + k * 9" :width="[150, 168, 110][k - 1]" height="4" rx="2" :fill="C.dim" />
      <rect v-if="p === 'dipper'" class="truth" x="-3" y="-3" width="202" :height="RH + 6" rx="7" fill="none" :stroke="C.gold" stroke-width="2" />
    </g></g>
    <g class="c-note">
      <text x="64" :y="RY(4) + 6" font-size="12.5" fill="#aab5c7">The model sees the rewritten text alone:</text>
      <text x="64" :y="RY(4) + 22" font-size="12.5" fill="#6f7d94">no original, no paraphraser name, no T0 comparison.</text>
    </g>

    <!-- 3 fan-out: the same texts, four ways -->
    <path v-for="(r, i) in REPR" :key="`f${r.k}`" class="fan" :d="`M262,${RY(1) + RH + 10} C282,${RY(1) + RH + 10} 278,${RY(i) + RH / 2} 298,${RY(i) + RH / 2}`" fill="none" :stroke="C.rule" stroke-width="1.6" />
    <g :transform="`translate(300,${RY(i)})`" v-for="(r, i) in REPR" :key="r.k"><g class="lane">
      <rect width="272" :height="RH" rx="5" :fill="C.bg2" :stroke="r.color" stroke-opacity="0.75" :stroke-dasharray="r.dash || undefined" />
      <text x="14" y="22" font-size="14.5" :fill="r.color">{{ r.label }}</text>
      <text x="14" y="40" font-size="12" fill="#aab5c7">{{ LANE_TXT[r.k][0] }}</text>
      <text x="14" y="55" font-size="11.5" fill="#6f7d94" class="t-mono">{{ LANE_TXT[r.k][1] }}</text>
    </g></g>

    <!-- 4 article-grouped split -->
    <rect class="split-frame" x="604" y="64" width="268" height="232" rx="6" fill="none" :stroke="C.rule" />
    <text class="zone" x="614" y="84" font-size="12" fill="#aab5c7">training articles (4 folds)</text>
    <rect class="zone" x="604" y="306" width="268" height="90" rx="6" fill="none" :stroke="C.ink2" stroke-dasharray="4 4" />
    <text class="zone" x="614" y="318" font-size="12" fill="#eef1f6">held-out articles (1 fold)</text>
    <text class="zone" x="862" y="390" text-anchor="end" font-size="11" fill="#6f7d94">illustrative blocks · 1 block = 1 article</text>
    <path v-for="(r, i) in REPR" :key="`l2s${r.k}`" class="l2s" :d="`M574,${RY(i) + RH / 2} L602,${RY(i) + RH / 2}`" fill="none" :stroke="r.color" stroke-width="1.4" stroke-opacity="0.7" />
    <g :transform="`translate(${startPos(a)[0]},${startPos(a)[1]})`" v-for="a in ART" :key="`art${a}`"><g :class="['art', `art-${a}`]">
      <rect x="-3" y="-3" width="40" height="32" rx="3" fill="none" :stroke="held.has(a) ? C.ink2 : C.rule" />
      <template v-for="(p, k) in PARA_ORDER" :key="p">
        <rect v-for="r in 3" :key="r" :x="k * 9" :y="(r - 1) * 9" width="7.5" height="7.5" rx="1" :fill="PARAPHRASERS[p].color" fill-opacity="0.8" />
      </template>
    </g></g>
    <g class="s-note">
      <text x="604" y="420" font-size="12" fill="#aab5c7">All 12 rewrites of an article stay on one side.</text>
      <text x="604" y="436" font-size="12" fill="#6f7d94">{{ co.folds }} folds × {{ co.repeats }} repeat · per dataset · train on T1–T3,</text>
      <text x="604" y="452" font-size="12" fill="#6f7d94">score each round on the held-out articles</text>
    </g>

    <!-- 5 classifiers and probabilities (illustrative) -->
    <path v-for="(r, i) in REPR" :key="`s2c${r.k}`" class="s2c" :d="`M874,${358} C890,358 884,${RY(i) + RH / 2} 900,${RY(i) + RH / 2}`" fill="none" :stroke="r.color" stroke-width="1.3" stroke-opacity="0.6" />
    <g v-for="(r, i) in REPR" :key="`c${r.k}`" :transform="`translate(902,${RY(i)})`">
      <g class="clf">
        <rect width="82" :height="RH" rx="5" :fill="C.bg2" :stroke="r.color" stroke-opacity="0.7" :stroke-dasharray="r.dash || undefined" />
        <text x="41" y="28" text-anchor="middle" font-size="12" fill="#eef1f6">logistic</text>
        <text x="41" y="44" text-anchor="middle" font-size="12" fill="#eef1f6">regression</text>
      </g>
      <g v-for="(p, k) in PARA_ORDER" :key="p" :transform="`translate(96,${4 + k * 15})`">
        <path class="p-lab" :d="markerPath(PARAPHRASERS[p].marker, 3.6)" transform="translate(4,5)" :fill="PARAPHRASERS[p].color" />
        <rect class="pbar" x="14" y="0" :width="PROBS[r.k][k] * 210" height="10" rx="2" :fill="PARAPHRASERS[p].color" :fill-opacity="k === argmax(PROBS[r.k]) ? 0.95 : 0.45" />
        <text v-if="k === argmax(PROBS[r.k])" class="pwin" :x="22 + PROBS[r.k][k] * 210" y="9.5" font-size="11.5" fill="#f2c14e">{{ PARAPHRASERS[p].label }}</text>
      </g>
    </g>
    <g class="p-title">
      <text x="900" y="420" font-size="12" fill="#aab5c7">Multinomial logistic regression, balanced classes;</text>
      <text x="900" y="436" font-size="12" fill="#6f7d94">C = {{ pr.char.C }} (TF-IDF), C = {{ pr.stylometric.C }} (features); highest probability</text>
      <text x="900" y="452" font-size="12" fill="#6f7d94">= prediction (shown for one Dipper text).</text>
      <text x="900" y="401" font-size="12" fill="#f2c14e">Illustrative probabilities, not model output</text>
    </g>

    <!-- 2 scale -->
    <g :transform="`translate(${64 + i * 196},486)`" v-for="(c, i) in COUNTS" :key="c.l"><g class="cnt">
      <text class="cnt-v num t-serif" font-size="30" fill="#eef1f6">0</text>
      <text y="22" font-size="12.5" fill="#aab5c7">{{ c.l }}</text>
    </g></g>
  </svg>
</template>
