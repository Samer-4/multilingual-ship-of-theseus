<script setup lang="ts">
// Is what survives true? Share of back-translated sentences the original contradicts (sentence-level NLI,
// DeBERTa-v3-large), per cell, against the judge's floor on one ChatGPT paraphrase of the same texts.
// Step 1: ChatGPT floor + Spanish. Step 2: Chinese. Step 3: adds / omits beside each bar.
// paraphraseRef (added for the combined team deck): the combined deck keeps the two pathways separate and passes
// :paraphrase-ref="false" to hide the corpus-paraphrase reference; the default (true) leaves the standalone deck as built.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath } from '../../theme/tokens'
import { linear } from '../../utils/chart'
import { cell, dz, pct, PIVOT_STYLE, REF_COLOR, SHORT, TRANSLATORS } from './dz'

const props = withDefaults(defineProps<{ paraphraseRef?: boolean }>(), { paraphraseRef: true })
const root = ref<SVGSVGElement>()
const X = linear([0, 0.35], [300, 900])
const V = dz.validity
const allRows = [
  { key: 'ChatGPT×1', label: 'ChatGPT ×1', p: null, step: 1 },
  ...TRANSLATORS.map(t => ({ key: cell(t, 'es'), label: SHORT[t], p: 'es' as const, step: 1 })),
  ...TRANSLATORS.map(t => ({ key: cell(t, 'zh'), label: SHORT[t], p: 'zh' as const, step: 2 })),
]
const rows = props.paraphraseRef ? allRows : allRows.filter(r => r.p)
const es0 = rows.findIndex(r => r.p === 'es')
const zh0 = rows.findIndex(r => r.p === 'zh')
// same spacing as before: a gap before the Spanish group (only when the reference row is above it) and before Chinese
const Y = (i: number) => 66 + i * 46 + (es0 > 0 && i >= es0 ? 16 : 0) + (i >= zh0 ? 16 : 0)
const ticks = [0, 0.1, 0.2, 0.3]

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  for (const step of [1, 2]) {
    tl.to(q(`.st${step} .bar`), { scaleX: 1, duration: 0.7, stagger: 0.06, ease: 'power2.out' })
    tl.to(q(`.st${step} .lab`), { opacity: 1, duration: 0.3, stagger: 0.05 }, '<0.1')
    tl.addLabel(`s${step}`)
  }
  tl.to(q('.extra'), { opacity: 1, duration: 0.4, stagger: 0.03 })
  tl.addLabel('s3')
}, {
  init: () => {
    gsap.set(root.value!.querySelectorAll('.bar'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(root.value!.querySelectorAll('.lab, .extra'), { opacity: 0 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <g class="axis">
      <line v-for="t in ticks" :key="t" class="gridline" :x1="X(t)" :x2="X(t)" y1="50" y2="520" />
      <text v-for="t in ticks" :key="`l${t}`" :x="X(t)" y="38" text-anchor="middle" font-size="12.5" class="num t-ink3">{{ pct(t) }}</text>
    </g>
    <text x="300" y="18" font-size="13" class="t-ink3">sentences contradicted by the original</text>
    <g class="extra">
      <text x="1010" y="38" text-anchor="middle" font-size="13" class="t-ink3">adds</text>
      <text x="1110" y="38" text-anchor="middle" font-size="13" class="t-ink3">omits</text>
      <text x="1200" y="38" text-anchor="middle" font-size="13" class="t-ink3">length</text>
    </g>
    <g v-for="(r, i) in rows" :key="r.key" :class="`st${r.step}`">
      <text x="236" :y="Y(i) + 16" text-anchor="end" font-size="15" class="t-ink lab">{{ r.label }}</text>
      <path v-if="r.p" class="lab" :d="markerPath(PIVOT_STYLE[r.p].marker, 5)" :transform="`translate(262,${Y(i) + 11})`" :fill="PIVOT_STYLE[r.p].color" />
      <rect class="bar" :x="X(0)" :y="Y(i)" :width="Math.max(2, X(V[r.key].contradicted.est) - X(0))" height="22" rx="3"
        :fill="r.p ? PIVOT_STYLE[r.p].color : REF_COLOR" fill-opacity="0.85" />
      <text class="lab num" :x="X(V[r.key].contradicted.est) + 8" :y="Y(i) + 16" font-size="14.5" fill="#eef1f6">{{ pct(V[r.key].contradicted.est, 1) }}</text>
      <g class="extra">
        <text x="1010" :y="Y(i) + 16" text-anchor="middle" font-size="14" class="num">{{ pct(V[r.key].added.est, 1) }}</text>
        <text x="1110" :y="Y(i) + 16" text-anchor="middle" font-size="14" class="num"
          :fill="V[r.key].omitted.est > 0.5 ? '#e58fa4' : undefined">{{ pct(V[r.key].omitted.est) }}</text>
        <text x="1200" :y="Y(i) + 16" text-anchor="middle" font-size="14" class="num"
          :fill="V[r.key].length !== null && V[r.key].length < 0.8 ? '#e58fa4' : undefined">{{ V[r.key].length === null ? '–' : `${Math.round(V[r.key].length * 100)}%` }}</text>
      </g>
    </g>
    <g v-if="paraphraseRef" class="st1"><text class="lab" x="300" :y="Y(0) - 8" font-size="12.5" :fill="REF_COLOR">judge's floor: one paraphrase</text></g>
  </svg>
</template>
