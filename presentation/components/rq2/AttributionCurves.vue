<script setup lang="ts">
// Slide 10: RQ2 results, full corpus (7 datasets pooled, char 2-5-gram TF-IDF, shared opening removed).
// Macro-F1 T0 -> T3 with 95% article-bootstrap CIs, the length-only control as ghost lines, and the share of
// non-OpenAI texts attributed to OpenAI (originals vs ChatGPT T3) ("rewriter takeover"). All values from results.json.
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { results, rq2Curve } from '../../data'
import { band, linear, pct, polyline, segLen } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const X = (i: number) => 120 + i * 160
const Y = linear([0, 0.8], [400, 30])
const chance = results.rq2.chance
const t0 = rq2Curve('original')[0]
const series = computed(() => PARA_ORDER.map((p) => {
  const c = rq2Curve(p)
  const pts = c.map((d, i) => [X(i), Y(d.f1)] as [number, number])
  const lc = rq2Curve(p, 'length_only')
  const lpts = lc.map((d, i) => [X(i), Y(d.f1)] as [number, number])
  return {
    p, c, pts, lpts,
    L: pts.slice(1).reduce((s, pt, i) => s + segLen(pts[i], pt), 0),
    band: band(c.map((_, i) => X(i)), c.map(d => Y(d.lo)), c.map(d => Y(d.hi))),
    gain: c[3].gain,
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
const take = results.rq2.takeover_full_T3.OpenAI.all
const bars = [{ k: 'original', label: 'Originals (T0)', v: take.original, color: C.ivory }, { k: 'chatgpt', label: 'After 3 ChatGPT rewrites', v: take.chatgpt, color: PARAPHRASERS.chatgpt.color }]
const byDs = results.corpus.datasets.map((d: string) => ({ d, v: results.rq2.takeover_full_T3.OpenAI[d].chatgpt as number })).sort((a: any, b: any) => a.v - b.v)
const dsRange = `${pct(byDs[0].v)} (${byDs[0].d}) to ${pct(byDs[byDs.length - 1].v)} (${byDs[byDs.length - 1].d}) across datasets`
const BW = 330
const dipperGain = series.value.find(s => s.p === 'dipper')!.gain

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.line'), { strokeDashoffset: 0, duration: 1.6, ease: 'power1.inOut', stagger: 0.05 }, 's0')
  tl.to(q('.band'), { opacity: 1, duration: 0.6 }, 's0+=0.8')
  tl.to(q('.dpt'), { opacity: 1, duration: 0.3, stagger: 0.02 }, 's0+=0.6')
  tl.to(q('.elab'), { opacity: 1, duration: 0.4 }, 's0+=1.3')
  tl.addLabel('s1')
  tl.to(q('.ghost'), { opacity: 1, duration: 0.6 }, 's1')
  tl.to(q('.gnote'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=0.3')
  tl.addLabel('s2')
  tl.to(q('.tk-head'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.tk-bar'), { scaleX: 1, duration: 0.8, stagger: 0.12, ease: 'power3.out' }, 's2+=0.2')
  tl.to(q('.tk-val'), { opacity: 1, duration: 0.3, stagger: 0.12 }, 's2+=0.6')
  tl.to(q('.tk-note'), { opacity: 1, duration: 0.5 }, 's2+=1.2')
  tl.addLabel('s3')
  tl.to(q('.gnote, .tk-note'), { opacity: 0.3, duration: 0.5 }, 's3')
  tl.to(q('.question'), { opacity: 1, y: 0, duration: 0.9, ease: 'power3.out' }, 's3')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    q('.line').forEach((p: any) => { const L = Number(p.dataset.l); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
    gsap.set(q('.band, .dpt, .elab, .ghost, .tk-head, .tk-val, .tk-note'), { opacity: 0 })
    gsap.set(q('.gnote, .question'), { opacity: 0, y: 10 })
    gsap.set(q('.tk-bar'), { scaleX: 0, transformOrigin: '0% 50%' })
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
    <!-- length-only ghosts -->
    <path v-for="s in series" :key="`g${s.p}`" class="ghost" :d="polyline(s.lpts)" fill="none" :stroke="PARAPHRASERS[s.p].color" stroke-width="1.4" stroke-dasharray="3 4" stroke-opacity="0.8" />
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
    <text :x="X(0)" y="444" font-size="12" fill="#6f7d94">char n-grams · 16,682 originals, 7 datasets · the opening every text shares with the human article is removed</text>
    <g class="elab">
      <text v-for="l in labels" :key="l.p" :x="X(3) + 12" :y="l.y" font-size="13" fill="#aab5c7">{{ PARAPHRASERS[l.p].label }} {{ l.v.toFixed(2) }}</text>
    </g>
    <g transform="translate(120,468)"><g class="gnote">
      <text font-size="14" fill="#eef1f6">Dotted: a classifier that only sees text length.</text>
      <text y="20" font-size="14" fill="#aab5c7">Dipper at T3: the text model gains {{ Math.abs(dipperGain!) < 0.005 ? '0.00' : (dipperGain! > 0 ? '+' : '') + dipperGain!.toFixed(2) }} over length alone.</text>
    </g></g>
    <!-- takeover -->
    <g transform="translate(790,40)">
      <text class="tk-head" font-size="15" fill="#eef1f6">Texts attributed to <tspan font-weight="700">OpenAI</tspan></text>
      <text class="tk-head" y="20" font-size="12.5" fill="#6f7d94">texts whose true source is not OpenAI · all 7 datasets</text>
      <g v-for="(b, i) in bars" :key="b.k" :transform="`translate(0,${56 + i * 56})`">
        <text class="tk-head" y="12" font-size="13.5" fill="#aab5c7">{{ b.label }}</text>
        <rect class="tk-head" x="0" y="20" :width="BW" height="14" rx="2" :fill="C.grid" />
        <rect class="tk-bar" x="0" y="20" :width="b.v * BW" height="14" rx="2" :fill="b.color" />
        <text class="tk-val num" :x="b.v * BW + 8" y="32" font-size="14" fill="#eef1f6">{{ pct(b.v) }}</text>
      </g>
      <text class="tk-note t-ink t-serif" y="200" font-size="17">ChatGPT relabels its input as its own family</text>
      <text class="tk-note" y="222" font-size="13" fill="#aab5c7">{{ dsRange }}</text>
    </g>
    <g transform="translate(640,526)"><g class="question">
      <text text-anchor="middle" font-size="25" class="t-ink t-serif" font-style="italic">What if the original identity is not simply disappearing, but being replaced?</text>
    </g></g>
  </svg>
</template>
