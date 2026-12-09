<script setup lang="ts">
// Identity after the round trip, three views on one slide (rows = the eight cells + ChatGPT x1).
// Step 1: traditional view, fine-tuned BERT macro-F1 over the 7 authors against the originals (P2_attribution_f1).
// Step 2: alternative view, open-set attribution with the cell's translator and ChatGPT as candidates (D3_open_set).
// Step 3: two grammars as donuts: how much a text changes (within-text ANOVA, mean over the change metrics) and
// which way style moves (PERMANOVA systematic share), plus the fingerprint kappas (C_identification).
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
const allRows = [
  ...TRANSLATORS.map(t => ({ key: cell(t, 'es'), label: SHORT[t], p: 'es' as const })),
  ...TRANSLATORS.map(t => ({ key: cell(t, 'zh'), label: SHORT[t], p: 'zh' as const })),
  { key: 'chatgpt×1', label: 'ChatGPT ×1', p: null },
]
const rows = props.paraphraseRef ? allRows : allRows.filter(r => r.p)
const Y = (i: number) => 74 + i * 40 + (i >= 4 ? 14 : 0) + (i >= 8 ? 14 : 0)
const X1 = linear([0, 0.75], [262, 482])
const X2 = linear([0, 1], [526, 856])
const t0 = dz.bert.T0
const SEGS = [
  { k: 'author', label: 'original author', color: C.ivory },
  { k: 'translator', label: 'its translator', color: C.gold },
  { k: 'chatgpt', label: 'ChatGPT', color: REF_COLOR },
  { k: 'other', label: 'another author', color: C.dim },
] as const
const segX = (key: string, k: string) => {
  let x = 0
  for (const s of SEGS) {
    if (s.k === k)
      break
    x += dz.open_set[key][s.k]
  }
  return x
}

// donuts
const T_COL = C.gold
const P_COL = '#8fb8de'
const I_COL = '#b49ad6'
const mag = dz.magnitude
const dir = dz.direction
const DONUTS = [
  {
    cls: 'd1', cy: 108, title: 'How much the text changes', method: 'two-way ANOVA', method2: `${mag.n_metrics} metrics, e.g. BLEU, chrF`,
    segs: [
      { k: 'translator', v: mag.translator, c: T_COL },
      { k: 'pivot', v: mag.pivot, c: P_COL },
      { k: 'interaction', v: mag.interaction, c: I_COL },
      { k: 'noise', v: 1 - mag.translator - mag.pivot - mag.interaction, c: C.dim },
    ],
    callout: { v: mag.pivot, c: P_COL, t: 'pivot' },
  },
  {
    cls: 'd2', cy: 284, title: 'Which way style moves', method: 'PERMANOVA, 150 frequent words', method2: '',
    segs: [
      { k: 'translator', v: dir.translator, c: T_COL },
      { k: 'pivot', v: dir.pivot, c: P_COL },
      { k: 'interaction', v: dir.interaction, c: I_COL },
    ],
    callout: { v: dir.translator, c: T_COL, t: 'translator' },
  },
]
const DCX = 966
const R0 = 40
const R1 = 64
function arc(a0: number, a1: number) {
  const p = (r: number, a: number) => `${DCX + r * Math.sin(a)},${r * -Math.cos(a)}`
  const big = a1 - a0 > Math.PI ? 1 : 0
  return `M${p(R1, a0)}A${R1},${R1} 0 ${big} 1 ${p(R1, a1)}L${p(R0, a1)}A${R0},${R0} 0 ${big} 0 ${p(R0, a0)}Z`
}
function wedges(segs: { v: number }[]) {
  let a = 0
  return segs.map((s) => {
    const a0 = a
    a += s.v * 2 * Math.PI
    return { ...s, d: arc(a0 + 0.012, a - 0.012) }
  })
}

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.c1'), { opacity: 1, duration: 0.3 })
  tl.to(q('.bar1'), { scaleX: 1, duration: 0.7, stagger: 0.05, ease: 'power2.out' }, '<')
  tl.to(q('.lab1'), { opacity: 1, duration: 0.3, stagger: 0.04 }, '<0.3')
  tl.addLabel('s1')
  tl.to(q('.c2'), { opacity: 1, duration: 0.3 })
  tl.to(q('.seg2'), { scaleX: 1, duration: 0.8, stagger: 0.02, ease: 'power2.out' }, '<')
  tl.to(q('.lab2'), { opacity: 1, duration: 0.3 }, '<0.4')
  tl.addLabel('s2')
  tl.to(q('.d1'), { opacity: 1, scale: 1, rotation: 0, duration: 0.6, ease: 'power2.out' })
  tl.to(q('.d2'), { opacity: 1, scale: 1, rotation: 0, duration: 0.6, ease: 'power2.out' }, '<0.25')
  tl.to(q('.c3'), { opacity: 1, duration: 0.4 }, '<0.2')
  tl.addLabel('s3')
}, {
  init: () => {
    const r = root.value!
    gsap.set(r.querySelectorAll('.bar1, .seg2'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(r.querySelectorAll('.c1, .c2, .c3, .lab1, .lab2'), { opacity: 0 })
    gsap.set(r.querySelectorAll('.d1, .d2'), { opacity: 0, scale: 0.7, rotation: -40, svgOrigin: `${DCX} 0` })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- row labels, shared by both left columns -->
    <g v-for="(r, i) in rows" :key="r.key">
      <text x="222" :y="Y(i) + 15" text-anchor="end" font-size="14.5" class="t-ink">{{ r.label }}</text>
      <path v-if="r.p" :d="markerPath(PIVOT_STYLE[r.p].marker, 5)" :transform="`translate(240,${Y(i) + 10})`" :fill="PIVOT_STYLE[r.p].color" />
    </g>
    <text x="64" :y="Y(1) + 34" font-size="13" :fill="PIVOT_STYLE.es.color">via Spanish</text>
    <text x="64" :y="Y(5) + 34" font-size="13" :fill="PIVOT_STYLE.zh.color">via Chinese</text>

    <!-- column 1: traditional view -->
    <g class="c1">
      <text x="262" y="22" font-size="14.5" class="t-ink">Original author still recognised</text>
      <text x="262" y="40" font-size="12" class="t-ink3">BERT macro-F1, 7 authors · chance 0.14</text>
      <line :x1="X1(t0)" :x2="X1(t0)" :y1="Y(0) - 8" :y2="Y(8) + 28" :stroke="C.ivory" stroke-width="1.5" />
      <text :x="X1(t0)" :y="Y(8) + 44" text-anchor="middle" font-size="12" :fill="C.ivory">originals {{ t0.toFixed(2) }}</text>
      <line :x1="X1(1 / 7)" :x2="X1(1 / 7)" :y1="Y(0) - 8" :y2="Y(8) + 28" :stroke="C.ink3" stroke-dasharray="3 4" />
    </g>
    <g v-for="(r, i) in rows" :key="`b${r.key}`">
      <rect class="bar1" :x="X1(0)" :y="Y(i)" :width="X1(dz.bert[r.key].f1) - X1(0)" height="20" rx="3"
        :fill="r.p ? PIVOT_STYLE[r.p].color : REF_COLOR" fill-opacity="0.88" />
      <text class="lab1 num" :x="X1(dz.bert[r.key].f1) - 6" :y="Y(i) + 15" text-anchor="end" font-size="12.5" :fill="C.bg">{{ dz.bert[r.key].f1.toFixed(2) }}</text>
    </g>

    <!-- column 2: alternative view (open set) -->
    <g class="c2">
      <text x="526" y="22" font-size="14.5" class="t-ink">Who is named as the author</text>
      <text x="526" y="40" font-size="12" class="t-ink3">translator and ChatGPT added as candidates</text>
      <g :transform="`translate(526,${Y(8) + 4})`">
        <g v-for="(s, j) in SEGS" :key="s.k" :transform="`translate(${(j % 2) * 170},${Math.floor(j / 2) * 20})`">
          <rect width="11" height="11" rx="2" :fill="s.color" /><text x="17" y="10" font-size="12">{{ s.label }}</text>
        </g>
      </g>
    </g>
    <g v-for="(r, i) in rows.slice(0, 8)" :key="`o${r.key}`">
      <rect v-for="s in SEGS" :key="s.k" class="seg2" :x="X2(segX(r.key, s.k))" :y="Y(i)"
        :width="Math.max(1, X2(dz.open_set[r.key][s.k]) - X2(0) - 1.5)" height="20" :fill="s.color" />
      <text class="lab2 num" :x="X2(0) + 3" :y="Y(i) + 15" font-size="11.5" :fill="C.bg">{{ pct(dz.open_set[r.key].author) }}</text>
      <text class="lab2 num" :x="X2(segX(r.key, 'translator')) + 5" :y="Y(i) + 15" font-size="12" :fill="C.bg">{{ pct(dz.open_set[r.key].translator) }}</text>
    </g>

    <!-- column 3: two grammars -->
    <line class="c3" x1="888" x2="888" y1="10" y2="500" :stroke="C.grid" />
    <g v-for="d in DONUTS" :key="d.cls">
      <g :transform="`translate(0,${d.cy})`">
        <g :class="d.cls">
          <path v-for="w in wedges(d.segs)" :key="w.k" :d="w.d" :fill="w.c" />
        </g>
        <text class="c3 t-serif num" :x="DCX" y="6" text-anchor="middle" font-size="19" :fill="d.callout.c">{{ pct(d.callout.v) }}</text>
        <text class="c3" :x="DCX" y="22" text-anchor="middle" font-size="10.5" :fill="d.callout.c">{{ d.callout.t }}</text>
        <text class="c3 t-ink" x="1048" y="-24" font-size="14">{{ d.title }}</text>
        <text class="c3 t-ink3" x="1048" y="-8" font-size="11">{{ d.method }}</text>
        <text v-if="d.method2" class="c3 t-ink3" x="1048" y="6" font-size="11">{{ d.method2 }}</text>
        <g v-for="(s, j) in d.segs" :key="`l${s.k}`" class="c3" :transform="`translate(1048,${(d.method2 ? 18 : 8) + j * 17})`">
          <rect width="10" height="10" rx="2" :fill="s.c" /><text x="16" y="9" font-size="12" class="num">{{ s.k }} <tspan fill="#eef1f6">{{ pct(s.v, s.v < 0.1 ? 1 : 0) }}</tspan></text>
        </g>
      </g>
    </g>
    <g class="c3">
      <text x="904" y="22" font-size="14.5" class="t-ink">Two grammars, two jobs</text>
      <text x="904" y="404" font-size="13" class="t-ink">Fingerprint from T1 alone (char n-grams):</text>
      <text x="904" y="426" font-size="13"><tspan :fill="T_COL">translator κ {{ dz.fingerprint.translator_kappa.toFixed(2) }}</tspan><tspan dx="10" :fill="P_COL">pivot κ {{ dz.fingerprint.pivot_kappa.toFixed(2) }}</tspan></text>
    </g>
  </svg>
</template>
