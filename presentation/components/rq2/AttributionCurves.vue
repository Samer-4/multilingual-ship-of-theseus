<script setup lang="ts">
// Slide 10: RQ2 results, full corpus (7 datasets pooled, char 2-5-gram TF-IDF, shared opening removed).
// Macro-F1 T0 -> T3 with 95% article-bootstrap CIs, then the share of the source signal above chance kept at T3
// ("retained" = (F1_T3 - chance) / (F1_T0 - chance), full_scores.csv). All values from results.json.
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { results, rq2Curve } from '../../data'
import { band, linear, polyline, segLen } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const X = (i: number) => 120 + i * 160
const Y = linear([0, 0.8], [400, 30])
const chance = results.rq2.chance
const t0 = rq2Curve('original')[0]
const series = computed(() => PARA_ORDER.map((p) => {
  const c = rq2Curve(p)
  const pts = c.map((d, i) => [X(i), Y(d.f1)] as [number, number])
  return {
    p, c, pts,
    L: pts.slice(1).reduce((s, pt, i) => s + segLen(pts[i], pt), 0),
    band: band(c.map((_, i) => X(i)), c.map(d => Y(d.lo)), c.map(d => Y(d.hi))),
  }
}))
// end labels, nudged apart
const labels = computed(() => {
  const ls = series.value.map(s => ({ p: s.p, y: s.pts[3][1] + 4, v: s.c[3].f1 })).sort((a, b) => a.y - b.y)
  for (let i = 1; i < ls.length; i++)
    if (ls[i].y - ls[i - 1].y < 16)
      ls[i].y = ls[i - 1].y + 16
  return ls
})
const kept = [...PARA_ORDER].map(p => ({ p, v: rq2Curve(p)[3].retained as number })).sort((a, b) => b.v - a.v)
const BW = 330

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.line'), { strokeDashoffset: 0, duration: 1.6, ease: 'power1.inOut', stagger: 0.05 }, 's0')
  tl.to(q('.band'), { opacity: 1, duration: 0.6 }, 's0+=0.8')
  tl.to(q('.dpt'), { opacity: 1, duration: 0.3, stagger: 0.02 }, 's0+=0.6')
  tl.to(q('.elab'), { opacity: 1, duration: 0.4 }, 's0+=1.3')
  tl.to(q('.cap1'), { opacity: 1, y: 0, duration: 0.5 }, 's0+=1.5')
  tl.addLabel('s1')
  tl.to(q('.kh'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.kbar'), { scaleX: 1, duration: 0.8, stagger: 0.12, ease: 'power3.out' }, 's1+=0.2')
  tl.to(q('.kval'), { opacity: 1, duration: 0.3, stagger: 0.12 }, 's1+=0.6')
  tl.to(q('.cap2'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=1.1')
  tl.addLabel('s2')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    q('.line').forEach((p: any) => { const L = Number(p.dataset.l); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
    gsap.set(q('.band, .dpt, .elab, .kh, .kval'), { opacity: 0 })
    gsap.set(q('.cap1, .cap2'), { opacity: 0, y: 10 })
    gsap.set(q('.kbar'), { scaleX: 0, transformOrigin: '0% 50%' })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- axes -->
    <line v-for="v in [0, 0.2, 0.4, 0.6, 0.8]" :key="v" class="gridline" :x1="X(0)" :x2="X(3)" :y1="Y(v)" :y2="Y(v)" />
    <text v-for="v in [0, 0.2, 0.4, 0.6, 0.8]" :key="`t${v}`" :x="X(0) - 12" :y="Y(v) + 4" text-anchor="end" font-size="12" class="num">{{ v.toFixed(1) }}</text>
    <text v-for="i in 4" :key="`x${i}`" :x="X(i - 1)" y="424" text-anchor="middle" font-size="13" class="t-mono">T{{ i - 1 }}</text>
    <text :transform="`translate(56,${Y(0.4)}) rotate(-90)`" text-anchor="middle" font-size="13" fill="#6f7d94">source macro-F1</text>
    <line :x1="X(0)" :x2="X(3)" :y1="Y(chance)" :y2="Y(chance)" :stroke="C.ink3" stroke-dasharray="5 5" />
    <text :x="X(3) + 10" :y="Y(chance) + 4" font-size="12" fill="#6f7d94">chance {{ chance.toFixed(2) }}</text>
    <!-- curves -->
    <path v-for="s in series" :key="`b${s.p}`" class="band" :d="s.band" :fill="PARAPHRASERS[s.p].color" fill-opacity="0.25" />
    <path v-for="s in series" :key="`l${s.p}`" class="line" :data-l="s.L" :d="polyline(s.pts)" fill="none" :stroke="PARAPHRASERS[s.p].color" stroke-width="2.4" stroke-linejoin="round" />
    <template v-for="s in series" :key="`p${s.p}`">
      <g v-for="(pt, i) in s.pts.slice(1)" :key="i" :transform="`translate(${pt[0]},${pt[1]})`">
        <path class="dpt" :d="markerPath(PARAPHRASERS[s.p].marker, 5)" :fill="PARAPHRASERS[s.p].color">
          <title>{{ PARAPHRASERS[s.p].label }} T{{ i + 1 }}: {{ s.c[i + 1].f1.toFixed(3) }} [{{ s.c[i + 1].lo.toFixed(3) }}, {{ s.c[i + 1].hi.toFixed(3) }}]</title>
        </path>
      </g>
    </template>
    <circle :cx="X(0)" :cy="Y(t0.f1)" r="7" :fill="C.ivory"><title>Originals T0: {{ t0.f1.toFixed(3) }} [{{ t0.lo.toFixed(3) }}, {{ t0.hi.toFixed(3) }}]</title></circle>
    <text :x="X(0) + 14" :y="Y(t0.f1) - 10" font-size="14" fill="#efe6d2">originals {{ t0.f1.toFixed(2) }}</text>
    <g class="elab">
      <text v-for="l in labels" :key="l.p" :x="X(3) + 12" :y="l.y" font-size="13" fill="#aab5c7">{{ PARAPHRASERS[l.p].label }} {{ l.v.toFixed(2) }}</text>
    </g>
    <text :x="X(0)" y="448" font-size="12" fill="#6f7d94">char n-grams · 16,682 originals, 7 datasets · the opening every text shares with the human article is removed</text>
    <g transform="translate(120,488)"><g class="cap1">
      <text font-size="20" class="t-ink t-serif">Round 1 removes most of the signal; it keeps falling to T3</text>
    </g></g>

    <!-- share of the signal kept -->
    <g transform="translate(790,40)">
      <text class="kh" font-size="15" fill="#eef1f6">Source signal kept at T3</text>
      <text class="kh" y="20" font-size="12.5" fill="#6f7d94">share of the originals' lead over chance</text>
      <g v-for="(b, i) in kept" :key="b.p" :transform="`translate(0,${50 + i * 52})`">
        <text class="kh" y="12" font-size="14" fill="#aab5c7">{{ PARAPHRASERS[b.p].label }}</text>
        <rect class="kh" x="0" y="20" :width="BW" height="16" rx="2" :fill="C.grid" />
        <rect class="kbar" x="0" y="20" :width="b.v * BW" height="16" rx="2" :fill="PARAPHRASERS[b.p].color" />
        <text class="kval num" :x="b.v * BW + 8" y="33" font-size="15" fill="#eef1f6">{{ Math.round(b.v * 100) }}%</text>
      </g>
      <g transform="translate(0,290)"><g class="cap2">
        <text font-size="19" class="t-ink t-serif">Pegasus keeps about half;</text>
        <text y="24" font-size="19" class="t-ink t-serif">ChatGPT about a fifth</text>
        <text y="48" font-size="13" fill="#aab5c7">Pegasus keeps the most in every dataset; ChatGPT the least in 6 of 7</text>
      </g></g>
    </g>
  </svg>
</template>
