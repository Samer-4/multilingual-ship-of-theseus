<script setup lang="ts">
// Slide 19: how strongly a text is paraphrased matters.
//   Left: retained BLEU, style and MPNet at T3 for the corpus's intensity settings (Pegasus slight/full, Dipper
//   low/default/high), on the retained scale (decay_curves.csv). Values below 0 are drawn to the left of 0.
//   Right: word edit rate of each round against the previous one (convergence_steps.csv): Dipper never settles.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { results } from '../../data'
import { linear, polyline, segLen } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const curve = (m: string, v: string) => results.rq1.curves[m][v].find((d: any) => d.round === 3).mean as number
const variants = [
  { v: 'pegasus(slight)', label: 'Pegasus · slight', base: 'pegasus', op: 0.55 },
  { v: 'pegasus', label: 'Pegasus · full', base: 'pegasus', op: 1 },
  { v: 'dipper(low)', label: 'Dipper · low', base: 'dipper', op: 0.55 },
  { v: 'dipper', label: 'Dipper · default', base: 'dipper', op: 1 },
  { v: 'dipper(high)', label: 'Dipper · high', base: 'dipper', op: 1 },
] as const
const metrics = [{ k: 'bleu', label: 'Wording' }, { k: 'style', label: 'Style' }, { k: 'mpnet_cosine', label: 'Meaning' }]
const CW = 110
const CX = (j: number) => 262 + j * 136
const ZERO = 22 // px reserved left of 0 for negative values
const BX = (j: number, x: number) => CX(j) + ZERO + x * (CW - ZERO)
const RY = (i: number) => 76 + i * 50

// right: word edit rate per step
const steps = ['T0→T1', 'T1→T2', 'T2→T3']
const SXs = (i: number) => 790 + i * 170
const SY = linear([0, 1], [310, 70])
const lines = PARA_ORDER.map((p) => {
  const pts = steps.map((s, i) => [SXs(i), SY(results.rq1.steps[p].word_edit_rate[s])] as [number, number])
  return { p, pts, d: polyline(pts), L: pts.slice(1).reduce((a, pt, i) => a + segLen(pts[i], pt), 0), vals: steps.map(s => results.rq1.steps[p].word_edit_rate[s] as number) }
})
const dip = results.rq1.steps.dipper.word_edit_rate
const dipRange = `${Math.round(Math.min(...steps.map(s => dip[s])) * 100)}–${Math.round(Math.max(...steps.map(s => dip[s])) * 100)}%`
const lab = (() => {
  const ls = lines.map(l => ({ p: l.p, y: l.pts[2][1] + 4 })).sort((a, b) => a.y - b.y)
  for (let i = 1; i < ls.length; i++) if (ls[i].y - ls[i - 1].y < 15) ls[i].y = ls[i - 1].y + 15
  return ls
})()

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.vrow'), { opacity: 1, duration: 0.3, stagger: 0.08 }, 's0')
  tl.to(q('.vbar'), { scaleX: 1, duration: 0.6, stagger: 0.03 }, 's0+=0.2')
  tl.to(q('.vval'), { opacity: 1, duration: 0.3, stagger: 0.03 }, 's0+=0.6')
  tl.to(q('.cap1'), { opacity: 1, y: 0, duration: 0.5 }, 's0+=1.0')
  tl.addLabel('s1')
  tl.to(q('.sax'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.sline'), { strokeDashoffset: 0, duration: 1.0, stagger: 0.06 }, 's1+=0.2')
  tl.to(q('.spt, .slab'), { opacity: 1, duration: 0.3, stagger: 0.02 }, 's1+=0.9')
  tl.to(q('.cap2'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=1.1')
  tl.addLabel('s2')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.vrow, .vval, .sax, .spt, .slab'), { opacity: 0 })
    q('.vbar').forEach((el: any) => gsap.set(el, { scaleX: 0, transformOrigin: el.dataset.neg ? '100% 50%' : '0% 50%' }))
    q('.sline').forEach((p: any) => { const L = Number(p.dataset.l); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
    gsap.set(q('.cap1, .cap2'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- left: intensity settings at T3 -->
    <text x="64" y="16" font-size="14" letter-spacing="1.4" fill="#6f7d94">KEPT AT T3, BY PARAPHRASE STRENGTH</text>
    <text v-for="(m, j) in metrics" :key="m.k" :x="CX(j) + ZERO" y="46" font-size="14" class="t-ink">{{ m.label }}</text>
    <g v-for="(row, i) in variants" :key="row.v" class="vrow">
      <text x="64" :y="RY(i) + 5" font-size="16" class="t-ink">{{ row.label }}</text>
      <g v-for="(m, j) in metrics" :key="m.k">
        <rect :x="BX(j, 0)" :y="RY(i) - 7" :width="CW - ZERO" height="14" rx="2" :fill="C.grid" />
        <line :x1="BX(j, 0)" :x2="BX(j, 0)" :y1="RY(i) - 11" :y2="RY(i) + 11" :stroke="C.ink3" />
        <rect class="vbar" :data-neg="curve(m.k, row.v) < 0 ? 1 : undefined"
              :x="curve(m.k, row.v) < 0 ? BX(j, 0) + curve(m.k, row.v) * (CW - ZERO) : BX(j, 0)" :y="RY(i) - 7"
              :width="Math.abs(curve(m.k, row.v)) * (CW - ZERO)" height="14" rx="2"
              :fill="PARAPHRASERS[row.base].color" :fill-opacity="row.op" />
        <text class="vval num t-ink" :x="BX(j, 0) + Math.max(0, curve(m.k, row.v)) * (CW - ZERO) + 5" :y="RY(i) + 5" font-size="12.5">{{ Math.abs(curve(m.k, row.v)) < 0.005 ? '0.00' : curve(m.k, row.v).toFixed(2) }}</text>
      </g>
    </g>
    <g transform="translate(64,372)"><g class="cap1">
      <text font-size="20" class="t-ink t-serif">A light paraphrase keeps most of the text</text>
      <text y="24" font-size="14" fill="#aab5c7">Dipper's strongest setting ends no closer to the original than an unrelated text</text>
    </g></g>

    <!-- right: change per round -->
    <line x1="690" x2="690" y1="0" y2="440" :stroke="C.grid" />
    <g class="sax">
      <text x="730" y="16" font-size="14" letter-spacing="1.4" fill="#6f7d94">WORDS CHANGED EACH ROUND</text>
      <line v-for="v in [0, 0.5, 1]" :key="v" class="gridline" :x1="SXs(0)" :x2="SXs(2)" :y1="SY(v)" :y2="SY(v)" />
      <text v-for="v in [0, 0.5, 1]" :key="`t${v}`" :x="SXs(0) - 10" :y="SY(v) + 4" text-anchor="end" font-size="12" class="num">{{ v * 100 }}%</text>
      <text v-for="(s, i) in steps" :key="s" :x="SXs(i)" :y="SY(0) + 22" text-anchor="middle" font-size="13" class="t-mono">{{ s }}</text>
    </g>
    <path v-for="l in lines" :key="l.p" class="sline" :data-l="l.L" :d="l.d" fill="none" :stroke="PARAPHRASERS[l.p].color" stroke-width="2.4" />
    <template v-for="l in lines" :key="`p${l.p}`">
      <g v-for="(pt, i) in l.pts" :key="i" :transform="`translate(${pt[0]},${pt[1]})`">
        <path class="spt" :d="markerPath(PARAPHRASERS[l.p].marker, 5)" :fill="PARAPHRASERS[l.p].color"><title>{{ PARAPHRASERS[l.p].label }} {{ steps[i] }}: {{ (l.vals[i] * 100).toFixed(0) }}%</title></path>
      </g>
    </template>
    <text v-for="l in lab" :key="`l${l.p}`" class="slab" :x="SXs(2) + 12" :y="l.y" font-size="13" fill="#aab5c7">{{ PARAPHRASERS[l.p].label }}</text>
    <g transform="translate(730,372)"><g class="cap2">
      <text font-size="20" class="t-ink t-serif">Dipper never settles</text>
      <text y="24" font-size="14" fill="#aab5c7">It rewrites {{ dipRange }} of the words every round; the others slow down</text>
    </g></g>
    <text x="64" y="530" font-size="12" fill="#6f7d94">Left: retained scale (1 = same as T0, 0 = like an unrelated original) · right: word edit rate against the previous round</text>
  </svg>
</template>
