<script setup lang="ts">
// Slide 18: wording vs meaning on two toy pairs.
//   Left, BLEU: clipped 1-4-gram precision of a close rewrite, computed here and checked against sacrebleu
//   (examples.json).
//   Right, BERTScore: a rewrite that shares no word, with the REAL roberta-large layer-17 cosines (word tokens only;
//   scripts/build_examples.py). The score shown is bert_score's own output (F1, then rescaled with its baseline),
//   not recomputed from the cells drawn here.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { examples } from '../../data'
import { goldRamp } from '../../utils/chart'

const root = ref<SVGSVGElement>()

// ---- BLEU ----
const refT: string[] = examples.bleu.reference.split(' ')
const hypT: string[] = examples.bleu.candidate.split(' ')
const grams = (t: string[], n: number) => t.slice(0, t.length - n + 1).map((_, i) => t.slice(i, i + n).join(' '))
const rows = [1, 2, 3, 4].map((n) => {
  const counts = new Map<string, number>()
  grams(refT, n).forEach(g => counts.set(g, (counts.get(g) ?? 0) + 1))
  const used = new Map<string, number>()
  let m = 0
  const hits: number[] = [] // candidate start positions of matched n-grams
  grams(hypT, n).forEach((g, i) => {
    const u = used.get(g) ?? 0
    if (u < (counts.get(g) ?? 0)) { used.set(g, u + 1); m++; hits.push(i) }
  })
  return { n, m, total: hypT.length - n + 1, p: m / (hypT.length - n + 1), hits }
})
const geo = Math.exp(rows.reduce((s, r) => s + Math.log(r.p), 0) / 4)
const bp = hypT.length < refT.length ? Math.exp(1 - refT.length / hypT.length) : 1
const bleu = bp * geo
const agrees = Math.abs(examples.bleu.sacrebleu.none.score - bleu) < 1e-4
const uniHit = new Set(rows[0].hits)
const refHit = new Set<number>()
rows[0].hits.forEach((i) => { const j = refT.findIndex((t, k) => t === hypT[i] && !refHit.has(k)); if (j >= 0) refHit.add(j) })

const CHW = 9.6
function boxes(toks: string[], x0: number) {
  let x = x0
  return toks.map((t) => { const w = t.length * CHW + 16; const b = { t, x, w }; x += w + 6; return b })
}
const refB = boxes(refT, 112)
const hypB = boxes(hypT, 112)
const BAR = 220

// ---- BERTScore ----
const B = examples.bertscore
const R: string[] = B.ref_tokens
const H: string[] = B.cand_tokens
const S: number[][] = H.map((_, i) => R.map((_, j) => B.full_sim[i + 1][j + 1])) // word tokens only
const CW = 29
const MX = 800
const MY = 188
const best = S.map(r => r.indexOf(Math.max(...r)))
const hi = { i: H.indexOf('vessel'), j: R.indexOf('ship') }
const shade = (v: number) => goldRamp((v - 0.6) / 0.4)
const F1 = B.check_bert_score.F1
const resc = B.rescaled.F1

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  // 1 BLEU: shared words light up, then the 1-4-gram precisions
  tl.to(q('.bl-hit'), { stroke: C.gold, duration: 0.4, stagger: 0.04 }, 's0')
  rows.forEach((r, k) => {
    tl.to(q(`.ng-${r.n}`), { opacity: 1, duration: 0.3 }, `s0+=${0.3 + k * 0.3}`)
    tl.to(q(`.ng-${r.n} .bar`), { scaleX: 1, duration: 0.5 }, `s0+=${0.4 + k * 0.3}`)
  })
  tl.addLabel('s1')
  // 2 BLEU score
  tl.to(q('.bl-score'), { opacity: 1, y: 0, duration: 0.6, ease: 'back.out(1.5)' }, 's1')
  tl.addLabel('s2')
  // 3 BERTScore: compare every word with every word by meaning
  tl.to(q('.bl'), { opacity: 0.5, duration: 0.4 }, 's2')
  tl.to(q('.axl'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.cell'), { opacity: 1, duration: 0.25, stagger: { each: 0.008, grid: [H.length, R.length], from: 'start' } }, 's2+=0.2')
  tl.to(q('.hipair'), { opacity: 1, duration: 0.4 }, 's2+=1.0')
  tl.addLabel('s3')
  // 4 best match per word -> score
  tl.to(q('.hipair'), { opacity: 0, duration: 0.3 }, 's3')
  tl.to(q('.ring'), { opacity: 1, duration: 0.3, stagger: 0.06 }, 's3')
  tl.to(q('.bs-score'), { opacity: 1, y: 0, duration: 0.6, ease: 'back.out(1.5)' }, 's3+=0.6')
  tl.to(q('.bl'), { opacity: 1, duration: 0.4 }, 's3+=0.6')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.ngrow, .axl, .cell, .hipair, .ring'), { opacity: 0 })
    gsap.set(q('.bar'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(q('.bl-score, .bs-score'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <line x1="660" x2="660" y1="0" y2="500" :stroke="C.grid" />

    <!-- BLEU: wording -->
    <g class="bl">
      <text x="64" y="16" font-size="14" letter-spacing="1.6" fill="#6f7d94">WORDING · BLEU</text>
      <text x="64" y="64" font-size="13" class="t-mono" fill="#6f7d94">T0</text>
      <text x="64" y="114" font-size="13" class="t-mono" fill="#6f7d94">T1</text>
      <g v-for="(b, i) in refB" :key="`r${i}`">
        <rect :class="{ 'bl-hit': refHit.has(i) }" :x="b.x" y="40" :width="b.w" height="34" rx="5" fill="none" :stroke="C.rule" stroke-width="1.6" />
        <text :x="b.x + b.w / 2" y="64" text-anchor="middle" font-size="19" class="t-ink t-serif">{{ b.t }}</text>
      </g>
      <g v-for="(b, i) in hypB" :key="`h${i}`">
        <rect :class="{ 'bl-hit': uniHit.has(i) }" :x="b.x" y="90" :width="b.w" height="34" rx="5" fill="none" :stroke="C.rule" stroke-width="1.6" />
        <text :x="b.x + b.w / 2" y="114" text-anchor="middle" font-size="19" class="t-ink t-serif">{{ b.t }}</text>
      </g>
      <text x="64" y="170" font-size="13" fill="#aab5c7">shared phrases of 1–4 words</text>
      <g v-for="(r, k) in rows" :key="r.n" :class="`ngrow ng-${r.n}`" :transform="`translate(64,${190 + k * 34})`">
        <text y="15" font-size="14" class="t-mono" fill="#aab5c7">{{ r.n }}-word</text>
        <text x="130" y="15" font-size="16" text-anchor="end" class="num t-ink">{{ r.m }}/{{ r.total }}</text>
        <rect x="146" y="4" :width="BAR" height="12" rx="2" :fill="C.grid" />
        <rect class="bar" x="146" y="4" :width="r.p * BAR" height="12" rx="2" :fill="C.gold" />
      </g>
      <g transform="translate(64,370)"><g class="bl-score">
        <text font-size="15" letter-spacing="1.4" fill="#6f7d94">BLEU</text>
        <text x="62" font-size="46" class="t-serif num" fill="#f2c14e">{{ bleu.toFixed(2) }}</text>
        <text y="34" font-size="15.5" class="t-ink">Many shared words, few shared long phrases.</text>
        <text y="56" font-size="13" fill="#6f7d94">1 = identical wording · checked against sacrebleu {{ agrees ? '✓' : '✗' }}</text>
      </g></g>
    </g>

    <!-- BERTScore: meaning -->
    <text x="700" y="16" font-size="14" letter-spacing="1.6" fill="#6f7d94">MEANING · BERTSCORE</text>
    <text x="700" y="64" font-size="13" class="t-mono" fill="#6f7d94">T0</text>
    <text x="700" y="114" font-size="13" class="t-mono" fill="#6f7d94">T1</text>
    <text x="740" y="64" font-size="19" class="t-ink t-serif">{{ B.reference }}</text>
    <text x="740" y="114" font-size="19" class="t-ink t-serif">{{ B.candidate }}</text>
    <g class="axl">
      <text v-for="(t, j) in R" :key="`c${j}`" :transform="`translate(${MX + j * CW + CW / 2 - 2},${MY - 8}) rotate(-60)`" font-size="13" class="t-serif" fill="#aab5c7">{{ t }}</text>
      <text v-for="(t, i) in H" :key="`l${i}`" :x="MX - 8" :y="MY + i * CW + CW / 2 + 4" text-anchor="end" font-size="13" class="t-serif" fill="#aab5c7">{{ t }}</text>
    </g>
    <template v-for="(row, i) in S" :key="`row${i}`">
      <g v-for="(v, j) in row" :key="j" class="cell">
        <rect :x="MX + j * CW" :y="MY + i * CW" :width="CW - 2" :height="CW - 2" rx="2" :fill="shade(v)">
          <title>cos({{ H[i] }}, {{ R[j] }}) = {{ v.toFixed(3) }}</title>
        </rect>
      </g>
    </template>
    <rect v-for="(j, i) in best" :key="`b${i}`" class="ring" :x="MX + j * CW - 1" :y="MY + i * CW - 1" :width="CW" :height="CW" rx="3" fill="none" :stroke="C.ink" stroke-width="2" />
    <g class="hipair">
      <rect :x="MX + hi.j * CW - 1" :y="MY + hi.i * CW - 1" :width="CW" :height="CW" rx="3" fill="none" :stroke="C.gold" stroke-width="2.5" />
      <text :x="MX + R.length * CW + 14" :y="MY + hi.i * CW + CW / 2 + 5" font-size="15" fill="#f2c14e">vessel ≈ ship {{ S[hi.i][hi.j].toFixed(2) }}</text>
    </g>
    <text class="ring" :x="MX + R.length * CW + 14" :y="MY + 2 * CW + CW / 2 + 5" font-size="14" fill="#eef1f6">each word keeps</text>
    <text class="ring" :x="MX + R.length * CW + 14" :y="MY + 2 * CW + CW / 2 + 23" font-size="14" fill="#eef1f6">its best match</text>
    <g transform="translate(700,474)"><g class="bs-score">
      <text font-size="15" letter-spacing="1.4" fill="#6f7d94">BERTSCORE</text>
      <text x="108" font-size="46" class="t-serif num" fill="#f2c14e">{{ resc.toFixed(2) }}</text>
      <text y="34" font-size="15.5" class="t-ink">No word in common, yet close in meaning.</text>
      <text y="56" font-size="13" fill="#6f7d94">bert_score F1 {{ F1.toFixed(2) }}, rescaled with its baseline · real RoBERTa-large similarities</text>
    </g></g>
  </svg>
</template>
