<script setup lang="ts">
// Slide 7: the retained scale (docs/metric_standard.md, pilot.metrics.retained). Three raw metric axes with their
// actual XSum floors (mean over 200 unrelated T0 pairs; median for word edit rate) slide and stretch so that
// "unrelated" lands on 0 and "identical" on 1. The distance axis flips. The gold example values are illustrative;
// they are visible from the start so the audience sees them carried onto the shared scale. The formula's terms are
// coloured like the marks they refer to (gold = the score, grey ring = floor, ivory = identical).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { results } from '../../data'
import Tex from '../core/Tex.vue'

const root = ref<SVGSVGElement>()
const F = results.rq1.floors.xsum
const X0 = 470
const X1 = 1050
interface Axis { key: string; label: string; kind: 'sim' | 'dist'; dom: [number, number]; floor: number; ident: number; ticks: number[]; y: number; ex: number }
const axes: Axis[] = [
  { key: 'mpnet_cosine', label: 'MPNet cosine', kind: 'sim', dom: [0, 1], floor: F.mpnet_cosine, ident: 1, ticks: [0, 0.5, 1], y: 64, ex: 0.85 },
  { key: 'bertscore_f1_rescaled', label: 'BERTScore F1 (rescaled)', kind: 'sim', dom: [-0.4, 1], floor: F.bertscore_f1_rescaled, ident: 1, ticks: [-0.4, 0, 0.5, 1], y: 170, ex: 0.55 },
  { key: 'word_edit_rate', label: 'word edit rate (distance)', kind: 'dist', dom: [0, 1.4], floor: F.word_edit_rate, ident: 0, ticks: [0, 0.5, 1, 1.4], y: 276, ex: 0.45 },
]
// stage 0: each metric on its own raw scale
const raw = (a: Axis, v: number) => 300 + ((v - a.dom[0]) / (a.dom[1] - a.dom[0])) * 860
// stage 1: retained scale shared by all metrics
const ret = (a: Axis, v: number) => (a.kind === 'sim' ? (v - a.floor) / (1 - a.floor) : (a.floor - v) / a.floor)
const shared = (a: Axis, v: number) => X0 + ret(a, v) * (X1 - X0)

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  axes.forEach((a, k) => {
    const g = root.value!.querySelector(`.ax-${k}`)!
    const at = `s0+=${k * 0.12}`
    tl.to(g.querySelector('.axline'), { attr: { x1: shared(a, a.dom[0]), x2: shared(a, a.dom[1]) }, duration: 1.2 }, at)
    g.querySelectorAll<SVGElement>('[data-v]').forEach((el) => {
      const v = Number(el.dataset.v)
      const attr = el.tagName === 'circle' ? { cx: shared(a, v) } : el.tagName === 'line' ? { x1: shared(a, v), x2: shared(a, v) } : { x: shared(a, v) }
      tl.to(el, { attr, duration: 1.2 }, at)
    })
  })
  tl.to(q('.guide, .common'), { opacity: 1, duration: 0.5 }, 's0+=0.9')
  tl.addLabel('s1')
  tl.to(q('.exr'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.formula'), { opacity: 1, y: 0, duration: 0.5, stagger: 0.15 }, 's1+=0.2')
  tl.addLabel('s2')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.guide, .common, .exr'), { opacity: 0 })
    gsap.set(q('.formula'), { opacity: 0, y: 8 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <line v-for="x in [X0, X1]" :key="x" class="guide" :x1="x" :x2="x" y1="30" y2="380" :stroke="x === X0 ? C.ink3 : C.ivory" stroke-dasharray="4 5" stroke-width="1.2" />
    <g v-for="(a, k) in axes" :key="a.key" :class="`ax-${k}`">
      <text x="64" :y="a.y + 5" font-size="17" class="t-ink">{{ a.label }}</text>
      <line class="axline" :x1="raw(a, a.dom[0])" :x2="raw(a, a.dom[1])" :y1="a.y" :y2="a.y" :stroke="C.rule" stroke-width="2" />
      <g v-for="t in a.ticks" :key="t">
        <line :data-v="t" :x1="raw(a, t)" :x2="raw(a, t)" :y1="a.y - 5" :y2="a.y + 5" :stroke="C.ink3" />
        <text :data-v="t" :x="raw(a, t)" :y="a.y + 24" text-anchor="middle" font-size="12" class="num" fill="#6f7d94">{{ t }}</text>
      </g>
      <!-- floor: unrelated T0 pair -->
      <circle :data-v="a.floor" :cx="raw(a, a.floor)" :cy="a.y" r="7" :fill="C.bg" :stroke="C.ink2" stroke-width="2" />
      <text :data-v="a.floor" :x="raw(a, a.floor)" :y="a.y - 14" text-anchor="middle" font-size="12.5" fill="#aab5c7">unrelated {{ a.floor.toFixed(2) }}</text>
      <!-- ceiling: identical text -->
      <circle :data-v="a.ident" :cx="raw(a, a.ident)" :cy="a.y" r="7" :fill="C.ivory" />
      <text :data-v="a.ident" :x="raw(a, a.ident)" :y="a.y - 14" text-anchor="middle" font-size="12.5" fill="#efe6d2">identical</text>
      <!-- illustrative raw value -->
      <g class="ex">
        <circle :data-v="a.ex" :cx="raw(a, a.ex)" :cy="a.y" r="5" :fill="C.gold" />
        <text :data-v="a.ex" :x="raw(a, a.ex)" :y="a.y + 42" text-anchor="middle" font-size="12.5" fill="#f2c14e">{{ a.ex }}<tspan class="exr"> → {{ ret(a, a.ex).toFixed(2) }} retained</tspan></text>
      </g>
    </g>
    <g class="common">
      <line :x1="X0" :x2="X1" y1="372" y2="372" :stroke="C.ink2" stroke-width="2" />
      <text :x="X0" y="398" text-anchor="middle" font-size="15" fill="#aab5c7">0 = unrelated T0 text</text>
      <text :x="X1" y="398" text-anchor="middle" font-size="15" fill="#efe6d2">1 = identical to T0</text>
      <text x="64" y="377" font-size="15" letter-spacing="1.5" fill="#6f7d94">RETAINED</text>
    </g>
    <foreignObject x="64" y="414" width="1150" height="126">
      <div class="formula fr"><Tex :expr="`\\text{similarity: }\\ \\text{retained}=\\dfrac{{\\color{#f2c14e}s}-{\\color{#aab5c7}\\text{floor}}}{{\\color{#efe6d2}1}-{\\color{#aab5c7}\\text{floor}}}`" /></div>
      <div class="formula fr2"><Tex :expr="`\\text{distance: }\\ \\text{retained}=\\dfrac{{\\color{#aab5c7}\\text{floor}}-{\\color{#f2c14e}d}}{{\\color{#aab5c7}\\text{floor}}}`" /></div>
      <div class="formula plainN">In plain words: retained 0.62 means the rewrite sits 62% of the way from an unrelated text (0) to an identical copy (1).</div>
      <div class="formula fn">floor = per-dataset mean over 200 unrelated T0 pairs (median for word edit rate); XSum shown. Values below 0 are possible. Gold values are illustrative.</div>
    </foreignObject>
  </svg>
</template>

<style scoped>
.fr, .fr2 { display: inline-block; font-size: 22px; margin-right: 60px; color: var(--ink); }
.plainN { font-size: 15.5px; color: var(--ink); margin-top: 4px; font-family: var(--sans); }
.fn { font-size: 13.5px; color: var(--ink3); margin-top: 6px; font-family: var(--sans); }
</style>
