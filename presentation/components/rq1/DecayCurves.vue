<script setup lang="ts">
// Slide 8: RQ1 results. Actual retained-scale curves T0 -> T3 (all 7 datasets, 16,682 originals, 95% article
// bootstrap CIs) for three metrics, drawn round by round; then the T3 endpoints fly into one shared axis to show
// the ordering wording < style < meaning. Metrics are configurable via props; numbers come from results.json.
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { results, rq1Curve } from '../../data'
import { band, fmt, linear, polyline, segLen } from '../../utils/chart'

const props = withDefaults(defineProps<{
  metrics?: { key: string; label: string }[]
  strip?: { key: string; label: string }[]
}>(), {
  metrics: () => [
    { key: 'bleu', label: 'Wording · BLEU' },
    { key: 'style', label: 'Style · combined score' },
    { key: 'bertscore_f1_rescaled', label: 'Meaning · BERTScore F1' },
  ],
  strip: () => [
    { key: 'bleu', label: 'Wording · BLEU' },
    { key: 'style', label: 'Style' },
    { key: 'bertscore_f1_rescaled', label: 'Meaning · BERTScore' },
    { key: 'mpnet_cosine', label: 'Meaning · MPNet cosine' },
  ],
})
const root = ref<SVGSVGElement>()
const PW = 300
const px0 = (k: number) => 110 + k * 380
const Y = linear([0, 1], [286, 36])
const X = (k: number, r: number) => px0(k) + r * (PW / 3)
const SX = linear([0, 1], [330, 830])
const SY = (i: number) => 374 + i * 40

const panels = computed(() => props.metrics.map((m, k) => ({
  ...m,
  k,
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
})))
// direct end labels for the last panel, nudged apart so they never overlap
const endLabels = computed(() => {
  const last = panels.value[panels.value.length - 1]
  const ls = last.series.map(s => ({ p: s.p, x: X(last.k, 3) + 12, y: s.pts[3][1] + 4 })).sort((a, b) => a.y - b.y)
  for (let i = 1; i < ls.length; i++)
    if (ls[i].y - ls[i - 1].y < 15)
      ls[i].y = ls[i - 1].y + 15
  return ls
})
const stripRows = computed(() => props.strip.map((s, i) => ({
  ...s,
  i,
  pts: PARA_ORDER.map(p => ({ p, v: rq1Curve(s.key, p).find(d => d.round === 3)!.mean, lo: rq1Curve(s.key, p).find(d => d.round === 3)!.lo, hi: rq1Curve(s.key, p).find(d => d.round === 3)!.hi })),
  from: props.metrics.findIndex(m => m.key === s.key),
})))
const gap = results.rq1.decay_gap
const gapT3 = PARA_ORDER.map(p => gap[p].find((g: any) => g.round === 3))
const gapRange = `+${fmt(Math.min(...gapT3.map((g: any) => g.mean)))} to +${fmt(Math.max(...gapT3.map((g: any) => g.mean)))}`
const gapAllPositive = gapT3.every((g: any) => g.lo > 0)
const gapMin = PARA_ORDER[gapT3.map((g: any) => g.mean).indexOf(Math.min(...gapT3.map((g: any) => g.mean)))]
const gapMax = PARA_ORDER[gapT3.map((g: any) => g.mean).indexOf(Math.max(...gapT3.map((g: any) => g.mean)))]
const t3range = (m: string) => { const v = PARA_ORDER.map(p => rq1Curve(m, p).find(d => d.round === 3)!.mean); return `${fmt(Math.min(...v))}–${fmt(Math.max(...v))}` }

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  for (let i = 0; i < 3; i++) {
    const at = i === 0 ? 's0' : 's1+=' + (i - 1) * 0.9
    tl.to(q(`.seg-${i}`), { strokeDashoffset: 0, duration: 0.9, ease: 'power1.inOut', stagger: 0.03 }, at)
    tl.to(q(`.band-${i}`), { opacity: 1, duration: 0.5 }, `${at}+=0.3`)
    tl.to(q(`.rpt-${i + 1}`), { opacity: 1, scale: 1, duration: 0.3, stagger: 0.03 }, `${at}+=0.7`)
    if (i === 0)
      tl.addLabel('s1')
  }
  tl.to(q('.endlab'), { opacity: 1, duration: 0.4 }, '>-0.2')
  tl.addLabel('s2')
  tl.to(q('.panel'), { opacity: 0.45, duration: 0.5 }, 's2')
  tl.to(q('.strip-axis'), { opacity: 1, duration: 0.5 }, 's2')
  const flies = [...q('.fly')] as HTMLElement[]
  const moving = flies.filter(el => Number(el.dataset.dx) !== 0)
  const fresh = flies.filter(el => Number(el.dataset.dx) === 0)
  tl.set(moving, { opacity: 1 }, 's2+=0.2')
  tl.to(moving, { x: 0, y: 0, duration: 1.1, stagger: 0.025, ease: 'power3.inOut' }, 's2+=0.2')
  tl.to(fresh, { opacity: 1, duration: 0.6, stagger: 0.03 }, 's2+=1.0')
  tl.to(q('.take'), { opacity: 1, y: 0, duration: 0.7, stagger: 0.25 }, 's2+=1.1')
  tl.addLabel('s3')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    // gap longer than the dash and offset past it, so the round caps leave no dot before the line is drawn
    q('.seg').forEach((p: any) => { const L = Number(p.dataset.l); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
    gsap.set(q('.band'), { opacity: 0 })
    gsap.set(q('.rpt-1, .rpt-2, .rpt-3'), { opacity: 0, scale: 0.3, transformOrigin: '50% 50%' })
    gsap.set(q('.endlab, .strip-axis'), { opacity: 0 })
    gsap.set(q('.take'), { opacity: 0, y: 10 })
    q('.fly').forEach((el: any) => gsap.set(el, { x: Number(el.dataset.dx), y: Number(el.dataset.dy), opacity: 0 }))
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <g v-for="pn in panels" :key="pn.key" class="panel">
      <text :x="px0(pn.k)" y="14" font-size="16" class="t-ink">{{ pn.label }}</text>
      <line v-for="v in [0, 0.25, 0.5, 0.75, 1]" :key="v" class="gridline" :x1="px0(pn.k)" :x2="px0(pn.k) + PW" :y1="Y(v)" :y2="Y(v)" />
      <text v-for="v in [0, 0.5, 1]" :key="`y${v}`" :x="px0(pn.k) - 8" :y="Y(v) + 4" text-anchor="end" font-size="12" class="num">{{ v }}</text>
      <text v-for="r in 4" :key="`x${r}`" :x="X(pn.k, r - 1)" y="306" text-anchor="middle" font-size="13" class="t-mono">T{{ r - 1 }}</text>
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
    </g>
    <text x="110" y="327" font-size="12.5" fill="#6f7d94">T0 = 1 by definition · 1 = identical to T0, 0 = unrelated text · bands: 95% article-bootstrap CI (narrow: n = 16,682)</text>

    <!-- shared T3 axis -->
    <g class="strip-axis">
      <text x="64" :y="SY(-0.75)" font-size="13" letter-spacing="1.5" fill="#6f7d94">RETAINED AT T3</text>
      <line v-for="v in [0, 0.25, 0.5, 0.75, 1]" :key="v" :x1="SX(v)" :x2="SX(v)" :y1="SY(0) - 18" :y2="SY(stripRows.length - 1) + 16" :stroke="C.grid" />
      <text v-for="v in [0, 0.5, 1]" :key="`t${v}`" :x="SX(v)" :y="SY(stripRows.length - 1) + 32" text-anchor="middle" font-size="12" class="num">{{ v }}</text>
      <g v-for="row in stripRows" :key="row.key">
        <text x="64" :y="SY(row.i) + 5" font-size="15" class="t-ink">{{ row.label }}</text>
        <line :x1="SX(Math.min(...row.pts.map(p => p.v)))" :x2="SX(Math.max(...row.pts.map(p => p.v)))" :y1="SY(row.i)" :y2="SY(row.i)" :stroke="C.ink3" stroke-width="2" />
      </g>
    </g>
    <template v-for="row in stripRows" :key="`m${row.key}`">
      <g v-for="pt in row.pts" :key="pt.p" class="fly"
         :data-dx="row.from >= 0 ? X(row.from, 3) - SX(pt.v) : 0"
         :data-dy="row.from >= 0 ? Y(pt.v) - SY(row.i) : 0">
        <path :transform="`translate(${SX(pt.v)},${SY(row.i)})`" :d="markerPath(PARAPHRASERS[pt.p].marker, 6)" :fill="PARAPHRASERS[pt.p].color" :stroke="C.bg" stroke-width="1.5">
          <title>{{ PARAPHRASERS[pt.p].label }} · {{ row.label }} at T3: {{ pt.v.toFixed(3) }} [{{ pt.lo.toFixed(3) }}, {{ pt.hi.toFixed(3) }}]</title>
        </path>
      </g>
    </template>
    <g transform="translate(880,364)"><g class="take">
      <text font-size="19" class="t-ink t-serif">Wording collapses <tspan font-size="14" fill="#aab5c7" font-family="var(--sans)">BLEU {{ t3range('bleu') }}</tspan></text>
      <text y="28" font-size="19" class="t-ink t-serif">Style fades too <tspan font-size="14" fill="#aab5c7" font-family="var(--sans)">{{ t3range('style') }}</tspan></text>
      <text y="56" font-size="19" class="t-ink t-serif">Meaning is most resilient <tspan font-size="14" fill="#aab5c7" font-family="var(--sans)">MPNet {{ t3range('mpnet_cosine') }}</tspan></text>
    </g></g>
    <g transform="translate(880,448)"><g class="take">
      <text font-size="13.5" fill="#aab5c7">How much depends on the metric and the paraphraser:</text>
      <text y="19" font-size="13.5" fill="#aab5c7">BERTScore leads style only by {{ gapRange }}</text>
      <text y="38" font-size="13.5" fill="#aab5c7">({{ PARAPHRASERS[gapMin].label }} to {{ PARAPHRASERS[gapMax].label }}; {{ gapAllPositive ? 'every 95% CI excludes 0' : 'not every CI excludes 0' }}).</text>
      <text y="57" font-size="13.5" fill="#aab5c7">Round 1 does most of the damage.</text>
    </g></g>
  </svg>
</template>
