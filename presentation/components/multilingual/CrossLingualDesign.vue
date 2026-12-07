<script setup lang="ts">
// Slide 18: the three detection conditions of the proposed extension. Reads results.multilingual (copied from
// data/manual/multilingual_extension.json). While a result is null the slot is drawn as an empty dashed frame labelled
// "not run"; add {f1, lo, hi} to the JSON and re-run build_data.py and it becomes a bar with a CI, no code change.
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { results } from '../../data'
import { linear } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const ML = results.multilingual
const conds = computed(() => ML.conditions.map((c: any, k: number) => ({
  ...c,
  k,
  slots: Object.entries(c.results).map(([code, r]: [string, any]) => ({ code, r })),
})))
const PX = (k: number) => 64 + k * 392
const PW = 352
const Y = linear([0, 1], [330, 150])
const done = computed(() => conds.value.some((c: any) => c.slots.some((s: any) => s.r)))

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  for (let k = 0; k < 3; k++) {
    tl.to(q(`.panel-${k}`), { opacity: 1, y: 0, duration: 0.6, ease: 'power3.out' }, `s${k}`)
    tl.to(q(`.panel-${k} .slot`), { opacity: 1, scaleY: 1, duration: 0.5, stagger: 0.06 }, `s${k}+=0.3`)
    tl.addLabel(`s${k + 1}`)
  }
  tl.to(q('.contrast'), { opacity: 1, y: 0, duration: 0.6, stagger: 0.2 }, 's3')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('[class^="panel-"]'), { opacity: 0, y: 14 })
    gsap.set(q('.slot'), { opacity: 0, scaleY: 0.2, transformOrigin: '50% 100%' })
    gsap.set(q('.contrast'), { opacity: 0, y: 8 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <g v-for="c in conds" :key="c.id" :transform="`translate(${PX(c.k)},0)`"><g :class="`panel-${c.k}`">
      <text x="0" y="18" font-size="13" letter-spacing="1.6" fill="#6f7d94">CONDITION {{ c.k + 1 }}</text>
      <text x="0" y="44" font-size="19" class="t-ink">{{ c.label }}</text>
      <!-- train -> test glyph -->
      <g transform="translate(0,66)">
        <rect width="96" height="38" rx="5" fill="none" :stroke="C.gold" />
        <text x="48" y="16" text-anchor="middle" font-size="11" fill="#6f7d94">train</text>
        <text x="48" y="31" text-anchor="middle" font-size="13" class="t-ink">{{ c.train }}</text>
        <path d="M106,19 H146" :stroke="C.ink3" stroke-width="1.5" />
        <path d="M140,14 L147,19 L140,24" fill="none" :stroke="C.ink3" stroke-width="1.5" />
        <rect x="156" width="96" height="38" rx="5" fill="none" :stroke="C.sky" />
        <text x="204" y="16" text-anchor="middle" font-size="11" fill="#6f7d94">test</text>
        <text x="204" y="31" text-anchor="middle" font-size="13" class="t-ink">{{ c.test }}</text>
      </g>
      <!-- result slots -->
      <line x1="0" :x2="PW" :y1="Y(ML.chance)" :y2="Y(ML.chance)" :stroke="C.ink3" stroke-dasharray="4 4" />
      <text v-if="c.k === 0" x="0" :y="Y(ML.chance) - 6" font-size="11" fill="#6f7d94">chance {{ ML.chance }}</text>
      <line x1="0" :x2="PW" :y1="Y(0)" :y2="Y(0)" :stroke="C.rule" />
      <g v-for="(s, i) in c.slots" :key="s.code" :transform="`translate(${(PW / c.slots.length) * i + (PW / c.slots.length - 44) / 2},0)`">
        <g class="slot">
          <template v-if="s.r">
            <rect x="0" :y="Y(s.r.f1)" width="44" :height="Y(0) - Y(s.r.f1)" rx="2" :fill="C.sky" />
            <line x1="22" x2="22" :y1="Y(s.r.lo)" :y2="Y(s.r.hi)" :stroke="C.ink" stroke-width="1.5" />
            <text x="22" :y="Y(s.r.hi) - 6" text-anchor="middle" font-size="12" class="num t-ink">{{ s.r.f1.toFixed(2) }}</text>
          </template>
          <template v-else>
            <rect x="0" :y="Y(1)" width="44" :height="Y(0) - Y(1)" rx="3" fill="none" :stroke="C.rule" stroke-dasharray="4 4" />
            <text x="22" :y="Y(0.62)" text-anchor="middle" font-size="18" fill="#3a4762">?</text>
          </template>
        </g>
        <text x="22" :y="Y(0) + 18" text-anchor="middle" font-size="12" class="t-mono">{{ s.code }}</text>
      </g>
      <text x="0" :y="Y(0) + 46" font-size="13" fill="#aab5c7">
        <tspan x="0" dy="0">{{ c.role.length > 52 ? c.role.slice(0, c.role.lastIndexOf(' ', 52)) : c.role }}</tspan>
        <tspan v-if="c.role.length > 52" x="0" dy="18">{{ c.role.slice(c.role.lastIndexOf(' ', 52) + 1) }}</tspan>
      </text>
    </g></g>
    <g transform="translate(64,438)"><g class="contrast">
      <text font-size="15" fill="#eef1f6">2 vs 1: does the authorship signal survive translation without retraining?</text>
    </g></g>
    <g transform="translate(64,464)"><g class="contrast">
      <text font-size="15" fill="#eef1f6">3 vs 2: is the signal still there if the detector learns the target language, or did translation erase it?</text>
    </g></g>
    <g transform="translate(64,494)"><g class="contrast">
      <text font-size="13" fill="#aab5c7">Controls: article-grouped splits as in RQ2/RQ3; translator identity tracked, because a detector can score by spotting MT artefacts instead of authorship.</text>
      <text y="20" font-size="13" fill="#6f7d94">{{ done ? 'Bars show results from data/manual/multilingual_extension.json.' : 'Dashed slots: not run. Task: ' + ML.task + ' · metric ' + ML.metric + '.' }}</text>
    </g></g>
  </svg>
</template>
