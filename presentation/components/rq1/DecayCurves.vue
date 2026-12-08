<script setup lang="ts">
// Slide 4: RQ1 results. Actual retained-scale curves T0 -> T3 (all 7 datasets, 16,682 originals, 95% article
// bootstrap CIs) for wording, style and two meaning metrics, drawn round by round, each panel captioned with its
// T3 range. All numbers come from results.json.
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { results, rq1Curve } from '../../data'
import { band, fmt, linear, polyline, segLen } from '../../utils/chart'

const props = withDefaults(defineProps<{ metrics?: { key: string; label: string; verdict: string }[] }>(), {
  metrics: () => [
    { key: 'bleu', label: 'Wording · BLEU', verdict: 'collapses' },
    { key: 'style', label: 'Style', verdict: 'fades' },
    { key: 'bertscore_f1_rescaled', label: 'Meaning · BERTScore', verdict: 'only just above style' },
    { key: 'mpnet_cosine', label: 'Meaning · MPNet', verdict: 'holds up best' },
  ],
})
const root = ref<SVGSVGElement>()
const PW = 210
const px0 = (k: number) => 96 + k * 282
const Y = linear([0, 1], [300, 40])
const X = (k: number, r: number) => px0(k) + r * (PW / 3)

const panels = computed(() => props.metrics.map((m, k) => {
  const v = PARA_ORDER.map(p => rq1Curve(m.key, p)[3].mean)
  return {
    ...m,
    k,
    range: `${fmt(Math.min(...v))}–${fmt(Math.max(...v))}`,
    series: PARA_ORDER.map((p) => {
      const c = rq1Curve(m.key, p)
      const pts = c.map(d => [X(k, d.round), Y(d.mean)] as [number, number])
      return {
        p,
        c,
        pts,
        segs: [0, 1, 2].map(i => ({ d: polyline([pts[i], pts[i + 1]]), L: segLen(pts[i], pts[i + 1]) })),
        bands: [0, 1, 2].map(i => band([X(k, i), X(k, i + 1)], [Y(c[i].lo), Y(c[i + 1].lo)], [Y(c[i].hi), Y(c[i + 1].hi)])),
      }
    }),
  }
}))
// direct end labels for the last panel, nudged apart so they never overlap
const endLabels = computed(() => {
  const last = panels.value[panels.value.length - 1]
  const ls = last.series.map(s => ({ p: s.p, x: X(last.k, 3) + 12, y: s.pts[3][1] + 4 })).sort((a, b) => a.y - b.y)
  for (let i = 1; i < ls.length; i++)
    if (ls[i].y - ls[i - 1].y < 15)
      ls[i].y = ls[i - 1].y + 15
  return ls
})
// share of the T3 loss already there at T1 (BERTScore), and BERTScore's lead over style at T3
const share = PARA_ORDER.map(p => results.rq1.round1_share[p].bertscore as number)
const shareRange = `${Math.round(Math.min(...share) * 100)}–${Math.round(Math.max(...share) * 100)}%`
const gapT3 = PARA_ORDER.map(p => results.rq1.decay_gap[p].find((g: any) => g.round === 3))
const gapRange = `+${fmt(Math.min(...gapT3.map((g: any) => g.mean)))} to +${fmt(Math.max(...gapT3.map((g: any) => g.mean)))}`

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  for (let i = 0; i < 3; i++) {
    const at = i === 0 ? 's0' : `s1+=${(i - 1) * 0.9}`
    tl.to(q(`.seg-${i}`), { strokeDashoffset: 0, duration: 0.9, ease: 'power1.inOut', stagger: 0.03 }, at)
    tl.to(q(`.band-${i}`), { opacity: 1, duration: 0.5 }, `${at}+=0.3`)
    tl.to(q(`.rpt-${i + 1}`), { opacity: 1, scale: 1, duration: 0.3, stagger: 0.03 }, `${at}+=0.7`)
    if (i === 0) {
      tl.to(q('.cap1'), { opacity: 1, y: 0, duration: 0.5 }, 's0+=0.9')
      tl.addLabel('s1')
    }
  }
  tl.to(q('.cap1'), { opacity: 0.4, duration: 0.4 }, 's1')
  tl.to(q('.endlab'), { opacity: 1, duration: 0.4 }, '>-0.2')
  tl.to(q('.t3'), { opacity: 1, y: 0, duration: 0.5, stagger: 0.15 }, '>-0.1')
  tl.addLabel('s2')
  tl.to(q('.cap1'), { opacity: 0, duration: 0.3 }, 's2')
  tl.to(q('.cap2'), { opacity: 1, y: 0, duration: 0.6 }, 's2+=0.2')
  tl.addLabel('s3')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    // gap longer than the dash and offset past it, so the round caps leave no dot before the line is drawn
    q('.seg').forEach((p: any) => { const L = Number(p.dataset.l); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
    gsap.set(q('.band'), { opacity: 0 })
    gsap.set(q('.rpt-1, .rpt-2, .rpt-3'), { opacity: 0, scale: 0.3, transformOrigin: '50% 50%' })
    gsap.set(q('.endlab'), { opacity: 0 })
    gsap.set(q('.t3, .cap1, .cap2'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <g v-for="pn in panels" :key="pn.key" class="panel">
      <text :x="px0(pn.k)" y="14" font-size="16" class="t-ink">{{ pn.label }}</text>
      <line v-for="v in [0, 0.25, 0.5, 0.75, 1]" :key="v" class="gridline" :x1="px0(pn.k)" :x2="px0(pn.k) + PW" :y1="Y(v)" :y2="Y(v)" />
      <text v-for="v in [0, 0.5, 1]" :key="`y${v}`" :x="px0(pn.k) - 8" :y="Y(v) + 4" text-anchor="end" font-size="12" class="num">{{ v }}</text>
      <text v-for="r in 4" :key="`x${r}`" :x="X(pn.k, r - 1)" y="322" text-anchor="middle" font-size="13" class="t-mono">T{{ r - 1 }}</text>
      <g v-for="s in pn.series" :key="s.p">
        <path v-for="(b, i) in s.bands" :key="`b${i}`" :class="`band band-${i}`" :d="b" :fill="PARAPHRASERS[s.p].color" fill-opacity="0.28" />
        <path v-for="(sg, i) in s.segs" :key="`s${i}`" :class="`seg seg-${i}`" :data-l="sg.L" :d="sg.d" fill="none" :stroke="PARAPHRASERS[s.p].color" stroke-width="2.2" stroke-linecap="round" />
        <g v-for="(pt, r) in s.pts" :key="`p${r}`" :transform="`translate(${pt[0]},${pt[1]})`"><g :class="r ? `rpt-${r}` : ''">
          <path :d="markerPath(PARAPHRASERS[s.p].marker, r ? 4.5 : 5)" :fill="r ? PARAPHRASERS[s.p].color : C.ivory">
            <title>{{ PARAPHRASERS[s.p].label }} T{{ r }}: {{ s.c[r].mean.toFixed(3) }} [{{ s.c[r].lo.toFixed(3) }}, {{ s.c[r].hi.toFixed(3) }}]</title>
          </path>
        </g></g>
      </g>
      <g v-if="pn.k === panels.length - 1" class="endlab">
        <text v-for="l in endLabels" :key="`l${l.p}`" :x="l.x" :y="l.y" font-size="13" fill="#aab5c7">{{ PARAPHRASERS[l.p].label }}</text>
      </g>
      <g :transform="`translate(${px0(pn.k)},366)`"><g class="t3">
        <text font-size="13" letter-spacing="1.2" fill="#6f7d94">AT T3</text>
        <text y="30" font-size="24" class="t-ink t-serif num">{{ pn.range }}</text>
        <text y="52" font-size="14.5" fill="#aab5c7">{{ pn.verdict }}</text>
      </g></g>
    </g>
    <g transform="translate(640,460)"><g class="cap1">
      <text text-anchor="middle" font-size="21" class="t-ink t-serif">Round 1 does most of the damage</text>
      <text y="24" text-anchor="middle" font-size="14" fill="#aab5c7">{{ shareRange }} of the T3 BERTScore loss is already there at T1</text>
    </g></g>
    <g transform="translate(640,466)"><g class="cap2">
      <text text-anchor="middle" font-size="21" class="t-ink t-serif">Wording goes first; meaning lasts longest, but how long depends on the metric</text>
      <text y="26" text-anchor="middle" font-size="14" fill="#aab5c7">BERTScore leads style by only {{ gapRange }} · Dipper changes the most · PaLM keeps the most wording and style</text>
    </g></g>
    <text x="96" y="530" font-size="13" fill="#aab5c7">Every metric is rescaled: <tspan fill="#efe6d2">1 = identical to T0</tspan>, 0 = as different as an unrelated original · bands: 95% CIs</text>
  </svg>
</template>
