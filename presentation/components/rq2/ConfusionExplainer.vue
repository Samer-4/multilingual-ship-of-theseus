<script setup lang="ts">
// Slide 11: precision, recall, F1 and macro-F1 on a small ILLUSTRATIVE 3-class example (12 texts), then the real
// 7-class task: Samer's RQ2 confusion counts for XSum originals (results.rq2.confusion_T0), row-normalised.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { results } from '../../data'
import { goldRamp } from '../../utils/chart'
import Tex from '../core/Tex.vue'

const root = ref<HTMLDivElement>()
const L = ['Human', 'LLM A', 'LLM B']
const M = [[4, 1, 0], [2, 2, 0], [0, 1, 2]] // rows = true, cols = predicted
const items: { t: number; p: number; k: number }[] = []
M.forEach((row, t) => row.forEach((n, p) => { for (let k = 0; k < n; k++) items.push({ t, p, k }) }))
const order = [0, 5, 9, 1, 6, 10, 2, 7, 11, 3, 4, 8].filter(i => i < items.length)
const colSum = L.map((_, j) => M.reduce((s, r) => s + r[j], 0))
const rowSum = M.map(r => r.reduce((a, b) => a + b, 0))
const P = L.map((_, i) => M[i][i] / colSum[i])
const R = L.map((_, i) => M[i][i] / rowSum[i])
const F = L.map((_, i) => (2 * P[i] * R[i]) / (P[i] + R[i]))
const macro = F.reduce((a, b) => a + b, 0) / 3
const acc = M.reduce((s, r, i) => s + r[i], 0) / items.length
const CELL = 92
const MX = 230
const MY = 40
const dotPos = (it: { t: number; p: number; k: number }) => ({ x: MX + it.p * CELL + 22 + (it.k % 3) * 24, y: MY + it.t * CELL + 26 + Math.floor(it.k / 3) * 24 })

// real 7x7
const cm = results.rq2.confusion_T0
const labels: string[] = cm.labels
const counts: number[][] = cm.counts
const rowN = counts.map(r => r.map(v => v / r.reduce((a, b) => a + b, 0)))
const RC = 40
const RX = 760
const RYY = 60

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  order.forEach((idx, n) => {
    const el = root.value!.querySelector(`.dot-${idx}`)
    tl.to(el, { x: 0, y: 0, opacity: 1, duration: 0.5, ease: 'power2.inOut' }, `s0+=${n * 0.09}`)
  })
  tl.to(q('.cnt'), { opacity: 1, duration: 0.3 }, '>-0.1')
  tl.addLabel('s1')
  tl.to(q('.colhl'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.fp'), { opacity: 1, y: 0, duration: 0.4 }, 's1+=0.2')
  tl.to(q('.colhl'), { opacity: 0, duration: 0.3 }, 's1+=1.1')
  tl.to(q('.rowhl'), { opacity: 1, duration: 0.4 }, 's1+=1.1')
  tl.to(q('.fr'), { opacity: 1, y: 0, duration: 0.4 }, 's1+=1.2')
  tl.addLabel('s2')
  tl.to(q('.rowhl'), { opacity: 0, duration: 0.3 }, 's2')
  tl.to(q('.fp, .fr'), { opacity: 0.4, duration: 0.4 }, 's2')
  tl.to(q('.ff, .fcls'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.12 }, 's2')
  tl.to(q('.fmacro'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=0.6')
  tl.addLabel('s3')
  tl.to(q('.real'), { opacity: 1, duration: 0.4 }, 's3')
  tl.to(q('.rcell'), { opacity: 1, scale: 1, duration: 0.3, stagger: { each: 0.012, grid: [7, 7], from: 'start' } }, 's3+=0.2')
  tl.to(q('.rdiag'), { opacity: 1, duration: 0.4 }, 's3+=1.0')
  tl.to(q('.toy'), { opacity: 0.35, duration: 0.5 }, 's3')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    items.forEach((it, i) => {
      const el = root.value!.querySelector(`.dot-${i}`)
      const d = dotPos(it)
      gsap.set(el, { x: 120 - d.x + (i % 2) * 18, y: MY + it.t * CELL + CELL / 2 - d.y, opacity: 0 })
    })
    gsap.set(q('.cnt, .colhl, .rowhl, .real, .rdiag'), { opacity: 0 })
    gsap.set(q('.fp, .fr, .ff, .fcls, .fmacro'), { opacity: 0, y: 8 })
    gsap.set(q('.rcell'), { opacity: 0, scale: 0.4, transformOrigin: '50% 50%' })
  },
})
</script>

<template>
  <div ref="root" class="cf">
    <svg viewBox="0 0 1280 544" width="1280" height="544" class="svg">
      <g class="toy">
        <text :x="MX + (3 * CELL) / 2" y="18" text-anchor="middle" font-size="13" fill="#6f7d94">predicted →</text>
        <text :transform="`translate(80,${MY + (3 * CELL) / 2}) rotate(-90)`" text-anchor="middle" font-size="13" fill="#6f7d94">true →</text>
        <text v-for="(l, j) in L" :key="`c${j}`" :x="MX + j * CELL + CELL / 2" :y="MY + 3 * CELL + 22" text-anchor="middle" font-size="14" class="t-ink">{{ l }}</text>
        <text v-for="(l, i) in L" :key="`r${i}`" :x="MX - 12" :y="MY + i * CELL + CELL / 2 + 5" text-anchor="end" font-size="14" class="t-ink">{{ l }}</text>
        <g v-for="(row, i) in M" :key="i">
          <rect v-for="(n, j) in row" :key="j" :x="MX + j * CELL" :y="MY + i * CELL" :width="CELL - 4" :height="CELL - 4" rx="4"
                :fill="i === j ? 'rgba(242,193,78,0.10)' : 'transparent'" :stroke="C.rule" />
        </g>
        <rect class="colhl" :x="MX - 3" :y="MY - 3" :width="CELL + 2" :height="3 * CELL + 2" rx="6" fill="none" :stroke="C.gold" stroke-width="2.5" />
        <rect class="rowhl" :x="MX - 3" :y="MY - 3" :width="3 * CELL + 2" :height="CELL + 2" rx="6" fill="none" :stroke="C.sky" stroke-width="2.5" />
        <circle v-for="(it, i) in items" :key="i" :class="`dot dot-${i}`" :cx="dotPos(it).x" :cy="dotPos(it).y" r="8"
                :fill="it.t === it.p ? C.gold : C.ink3" />
        <g class="cnt">
          <template v-for="(row, i) in M" :key="`n${i}`">
            <text v-for="(n, j) in row" :key="j" :x="MX + j * CELL + CELL - 12" :y="MY + i * CELL + CELL - 12" text-anchor="end" font-size="13" class="num" fill="#aab5c7">{{ n }}</text>
          </template>
        </g>
      </g>
      <!-- real 7x7 -->
      <g class="real">
        <text :x="RX" y="24" font-size="15" class="t-ink">The real task: 7 sources (XSum originals)</text>
        <text :x="RX" y="44" font-size="12" fill="#6f7d94">row-normalised · char n-grams · {{ cm.counts.flat().reduce((a: number, b: number) => a + b, 0) }} predictions</text>
        <text v-for="(l, j) in labels" :key="`rc${j}`" :transform="`translate(${RX + j * RC + RC / 2 + 4},${RYY + 7 * RC + 10}) rotate(40)`" font-size="11.5" fill="#aab5c7">{{ l }}</text>
        <text v-for="(l, i) in labels" :key="`rr${i}`" :x="RX - 8" :y="RYY + i * RC + RC / 2 + 4" text-anchor="end" font-size="11.5" fill="#aab5c7">{{ l }}</text>
      </g>
      <template v-for="(row, i) in rowN" :key="`rn${i}`">
        <g v-for="(v, j) in row" :key="j" :transform="`translate(${RX + j * RC},${RYY + i * RC})`">
          <g class="rcell">
            <rect :width="RC - 3" :height="RC - 3" rx="2" :fill="goldRamp(v / 0.75)"><title>true {{ labels[i] }} → predicted {{ labels[j] }}: {{ counts[i][j] }} ({{ (v * 100).toFixed(0) }}% of row)</title></rect>
          </g>
          <text v-if="i === j" class="rdiag num" :x="(RC - 3) / 2" :y="RC / 2 + 3" text-anchor="middle" font-size="11" :fill="v > 0.4 ? '#0c1424' : '#eef1f6'">{{ (v * 100).toFixed(0) }}</text>
        </g>
      </template>
    </svg>
    <div class="formulas toy">
      <div class="fp"><Tex :expr="`\\text{precision}_{\\text{Human}}=\\tfrac{\\text{correct}}{\\text{predicted Human}}=\\tfrac{${M[0][0]}}{${colSum[0]}}=${P[0].toFixed(2)}`" /></div>
      <div class="fr"><Tex :expr="`\\text{recall}_{\\text{Human}}=\\tfrac{\\text{correct}}{\\text{truly Human}}=\\tfrac{${M[0][0]}}{${rowSum[0]}}=${R[0].toFixed(2)}`" /></div>
      <div class="ff"><Tex :expr="`F_1=\\tfrac{2PR}{P+R}`" /></div>
      <div class="fcls"><span v-for="(l, i) in L" :key="l" class="cls">{{ l }} <b class="num">{{ F[i].toFixed(2) }}</b></span></div>
      <div class="fmacro"><Tex :expr="`\\text{macro-}F_1=\\tfrac{1}{K}\\sum_k F_{1,k}=${macro.toFixed(2)}`" />
        <div class="fmn">In plain words: F1 balances “how often right when it says Human” and “how many Humans it finds”; macro-F1 averages that over classes, so a rare class counts as much as a common one. Accuracy here {{ acc.toFixed(2) }} · chance = 1/K.</div></div>
    </div>
    <div class="realnote real">
      <div class="rn1">macro-F1 <b>{{ cm.macro_f1_pooled.toFixed(2) }}</b> vs chance {{ (1 / 7).toFixed(2) }}: about {{ Math.round(cm.macro_f1_pooled * 7) }}× better than guessing</div>
      Samer's matched XSum run (193 documents, 31 articles, full text)
    </div>
  </div>
</template>

<style scoped>
.cf { position: absolute; inset: 0; }
.svg { position: absolute; left: 0; top: 0; }
.formulas { position: absolute; left: 80px; top: 340px; width: 640px; font-size: 19px; color: var(--ink); }
.formulas > div { line-height: 1.25; }
.formulas > div { margin-bottom: 6px; }
.fp, .fr { font-size: 17px; }
.ff { display: inline-block; margin-right: 18px; }
.fcls { display: inline-block; font-size: 15px; color: var(--ink2); }
.cls { margin-right: 14px; }
.cls b { color: var(--ink); font-weight: 600; }
.fmn { font-size: 13px; color: var(--ink3); }
.realnote { position: absolute; left: 760px; top: 416px; width: 460px; font-size: 13px; color: var(--ink3); }
.rn1 { font-size: 15.5px; color: var(--ink); margin-bottom: 3px; }
.rn1 b { color: var(--gold); font-weight: 600; }
</style>
