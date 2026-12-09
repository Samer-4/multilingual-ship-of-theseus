<script setup lang="ts">
// Steering without the original. Per pivot, the share of contradicted sentences for four ways to choose a round
// trip: an average translator, the best fixed translator (Qwen), per-text choice by cross-grammar consensus
// (NLI entailment by the other 7 round trips; never sees the original), and an oracle that sees the original.
// Step 1: average + best fixed + oracle. Step 2: consensus. Step 3: embedding agreement + AUCs.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { linear } from '../../utils/chart'
import { dz, pct, PIVOT_STYLE } from './dz'

const root = ref<SVGSVGElement>()
const X = linear([0, 0.26], [260, 1180])
const S = dz.steering
// ann: where each lane's two summary lines sit (Spanish: beside its lower labels, which leave the right side free;
// Chinese: below the lane), so the Spanish summary no longer crowds the Chinese lane's upper labels
const LANES = [{ p: 'es' as const, y: 140, ann: 32 }, { p: 'zh' as const, y: 340, ann: 76 }]
const MARKS = [
  { k: 'average', label: 'average translator', step: 1, color: C.ink3, dy: -20 },
  { k: 'best_fixed', label: 'always Qwen', step: 1, color: C.ink2, dy: 32 },
  { k: 'oracle', label: 'oracle (sees original)', step: 1, color: C.ivory, dy: 32 },
  { k: 'consensus', label: 'consensus pick', step: 2, color: C.gold, dy: -20 },
  { k: 'embedding', label: 'e5 agreement pick', step: 3, color: '#b49ad6', dy: -58 },
] as const
const ticks = [0, 0.05, 0.1, 0.15, 0.2, 0.25]

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  for (const step of [1, 2, 3]) {
    tl.to(q(`.m${step}`), { opacity: 1, scale: 1, duration: 0.5, stagger: 0.08, ease: 'back.out(2)' })
    tl.to(q(`.l${step}`), { opacity: 1, duration: 0.3 }, '<0.2')
    tl.addLabel(`s${step}`)
  }
}, {
  init: () => {
    gsap.set(root.value!.querySelectorAll('.mk'), { opacity: 0, scale: 0.5, transformOrigin: '50% 50%' })
    gsap.set(root.value!.querySelectorAll('.lb'), { opacity: 0 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <g class="axis">
      <line v-for="t in ticks" :key="t" class="gridline" :x1="X(t)" :x2="X(t)" y1="60" y2="440" />
      <text v-for="t in ticks" :key="`l${t}`" :x="X(t)" y="464" text-anchor="middle" font-size="12.5" class="num t-ink3">{{ pct(t) }}</text>
    </g>
    <text :x="X(0.26)" y="490" text-anchor="end" font-size="14" class="t-ink">sentences contradicted (lower is better) →</text>
    <g v-for="ln in LANES" :key="ln.p">
      <text x="230" :y="ln.y + 6" text-anchor="end" font-size="17" :fill="PIVOT_STYLE[ln.p].color">{{ PIVOT_STYLE[ln.p].label }}</text>
      <line :x1="X(S[ln.p].oracle)" :x2="X(S[ln.p].average)" :y1="ln.y" :y2="ln.y" :stroke="C.rule" stroke-width="3" class="mk m1" />
      <g v-for="m in MARKS" :key="m.k">
        <circle :class="`mk m${m.step}`" :cx="X(S[ln.p][m.k])" :cy="ln.y" :r="m.k === 'consensus' ? 10 : 7" :fill="m.color" />
        <text :class="`lb l${m.step} num`" :x="X(S[ln.p][m.k])" :y="ln.y + m.dy" text-anchor="middle" font-size="13" :fill="m.color">{{ m.label }}</text>
        <text :class="`lb l${m.step} num`" :x="X(S[ln.p][m.k])" :y="ln.y + m.dy + (m.dy < 0 ? -18 : 18)" text-anchor="middle" font-size="14" fill="#eef1f6">{{ pct(S[ln.p][m.k], 1) }}</text>
      </g>
      <text class="lb l2" :x="X(0.26)" :y="ln.y + ln.ann" text-anchor="end" font-size="14" :fill="C.gold">
        consensus closes {{ pct(S[ln.p].gap_closed_vs_best) }} of the gap from Qwen to the oracle
      </text>
      <text class="lb l3 num t-ink3" :x="X(0.26)" :y="ln.y + ln.ann + 22" text-anchor="end" font-size="13">
        flags contradicted sentences: AUC {{ S[ln.p].auc.toFixed(2) }} (consensus) vs {{ S[ln.p].auc_embedding.toFixed(2) }} (e5)
      </text>
    </g>
  </svg>
</template>
