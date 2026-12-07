<script setup lang="ts">
// Supplementary: RQ2 retained attribution at T3 by dataset (full corpus, char n-grams, opening removed).
// retained = (F1_T3 - chance) / (F1_T0 - chance): 1 = as identifiable as the original, 0 = chance.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { results } from '../../data'
import { goldRamp } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const T = results.rq2.retained_by_dataset_T3
const DS = [...results.corpus.datasets, 'all']
const CX = (j: number) => 260 + j * 112
const RY = (i: number) => 40 + i * 74

useStepTimeline(root, (tl) => {
  tl.to(root.value!.querySelectorAll('.cell'), { opacity: 1, scale: 1, duration: 0.3, stagger: 0.015 }, 's0')
  tl.addLabel('s1')
}, { init: () => gsap.set(root.value!.querySelectorAll('.cell'), { opacity: 0, scale: 0.5, transformOrigin: '50% 50%' }) })
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <text v-for="(d, j) in DS" :key="d" :x="CX(j) + 50" y="24" text-anchor="middle" font-size="14" class="t-mono" :fill="d === 'all' ? '#eef1f6' : '#aab5c7'">{{ d }}</text>
    <g v-for="(p, i) in PARA_ORDER" :key="p">
      <g :transform="`translate(100,${RY(i) + 32})`"><path :d="markerPath(PARAPHRASERS[p].marker, 6)" :fill="PARAPHRASERS[p].color" /></g>
      <text x="116" :y="RY(i) + 37" font-size="16" class="t-ink">{{ PARAPHRASERS[p].label }}</text>
      <g v-for="(d, j) in DS" :key="d" :transform="`translate(${CX(j)},${RY(i)})`">
        <g class="cell">
          <rect width="100" height="64" rx="4" :fill="goldRamp(T[d][p] / 0.75)" :stroke="d === 'all' ? '#eef1f6' : 'none'" />
          <text x="50" y="38" text-anchor="middle" font-size="17" class="num" :fill="T[d][p] > 0.45 ? '#0c1424' : '#eef1f6'">{{ T[d][p].toFixed(2) }}</text>
        </g>
      </g>
    </g>
    <text x="100" y="360" font-size="13" fill="#aab5c7">Retained attribution at T3 = (F1 at T3 − chance) / (F1 at T0 − chance) · 1 = as identifiable as the original, 0 = chance.</text>
    <text x="100" y="380" font-size="13" fill="#6f7d94">Full corpus, per-dataset classifiers, char 2–5-gram TF-IDF, shared opening removed. Pegasus retains the most everywhere; ChatGPT the least in six of seven datasets.</text>
  </svg>
</template>
