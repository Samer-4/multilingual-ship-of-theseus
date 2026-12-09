<script setup lang="ts">
// RQ3 slide B: paraphraser identification on the FULL corpus (7 datasets pooled), raw macro-F1 T1 -> T3 per
// representation with 95% article-bootstrap CIs (Sam's full_scores_main.csv), and the paired article-bootstrap
// T3 - T1 gains with their dataset-level consistency (extended analysis, full_ext_round_effects.csv).
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { rq3Full, rq3FullCurve } from '../../data'
import { linear, polyline, segLen } from '../../utils/chart'
import { fmtSigned, REPR } from './repr'

const root = ref<SVGSVGElement>()
const STAGES = ['T1', 'T2', 'T3']
const X = (i: number) => 150 + i * 190
const Y = linear([0.2, 1.0], [404, 24])
const chance = rq3Full.cohort.chance
const co = rq3Full.cohort
const lines = computed(() => REPR.map((r) => {
  const d = rq3FullCurve(r.k)
  const pts = d.map((v, i) => [X(i), Y(v.f1)] as [number, number])
  return { ...r, d, pts, L: segLen(pts[0], pts[1]) + segLen(pts[1], pts[2]) }
}))
const labelY = computed(() => {
  const ls = lines.value.map(l => ({ k: l.k, y: l.pts[2][1] + 4 })).sort((a, b) => a.y - b.y)
  for (let i = 1; i < ls.length; i++)
    if (ls[i].y - ls[i - 1].y < 21) ls[i].y = ls[i - 1].y + 21
  return Object.fromEntries(ls.map(l => [l.k, l.y]))
})
const maxHalf = Math.max(...REPR.flatMap(r => rq3FullCurve(r.k).map(v => (v.hi - v.lo) / 2)))
const char3 = rq3Full.main.tfidf_char.T3
const gains = REPR.map(r => ({ ...r, g: rq3Full.round_gain[r.k].macro_f1, n: rq3Full.datasets_positive[r.k] }))
const textGains = gains.filter(g => g.k !== 'length_only').map(g => g.g.delta)
const lenGain = gains.find(g => g.k === 'length_only')!.g

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  // 1 linguistic representations
  tl.to(q('.mline.lin'), { strokeDashoffset: 0, duration: 1.2, stagger: 0.12, ease: 'power1.inOut' }, 's0')
  tl.to(q('.mpt.lin, .whisk.lin'), { opacity: 1, duration: 0.3, stagger: 0.02 }, 's0+=0.6')
  tl.to(q('.mlab.lin'), { opacity: 1, duration: 0.4 }, 's0+=1.1')
  tl.addLabel('s1')
  // 2 length-only control
  tl.to(q('.mline.len'), { strokeDashoffset: 0, duration: 1.0, ease: 'power1.inOut' }, 's1')
  tl.to(q('.mpt.len, .whisk.len, .mlab.len'), { opacity: 1, duration: 0.4 }, 's1+=0.6')
  tl.to(q('.lennote'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=0.8')
  tl.addLabel('s2')
  // 3 emphasise char n-grams at T3
  tl.to(q('.g-tfidf_word, .g-stylometric, .g-length_only'), { opacity: 0.35, duration: 0.5 }, 's2')
  tl.to(q('.ring'), { opacity: 1, scale: 1, duration: 0.5, ease: 'back.out(2)' }, 's2+=0.2')
  tl.to(q('.callout'), { opacity: 1, x: 0, duration: 0.5 }, 's2+=0.3')
  tl.addLabel('s3')
  // 4 paired bootstrap: every representation improves in every dataset; the length caveat
  tl.to(q('.g-tfidf_word, .g-stylometric, .g-length_only'), { opacity: 1, duration: 0.5 }, 's3')
  tl.to(q('.callout'), { opacity: 0.45, duration: 0.5 }, 's3')
  tl.to(q('.gp-head'), { opacity: 1, duration: 0.4 }, 's3')
  tl.to(q('.gp-row'), { opacity: 1, x: 0, duration: 0.45, stagger: 0.1 }, 's3+=0.15')
  tl.to(q('.gp-note'), { opacity: 1, y: 0, duration: 0.5 }, 's3+=0.7')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    q('.mline').forEach((p: any) => { const L = Number(p.dataset.l); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
    gsap.set(q('.mpt, .whisk, .mlab, .gp-head, .callout'), { opacity: 0 })
    gsap.set(q('.callout'), { x: -10 })
    gsap.set(q('.ring'), { opacity: 0, scale: 0.4, transformOrigin: '50% 50%' })
    gsap.set(q('.lennote, .gp-note'), { opacity: 0, y: 8 })
    gsap.set(q('.gp-row'), { opacity: 0, x: -12 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- axes and chance (visible from the start) -->
    <line v-for="v in [0.2, 0.4, 0.6, 0.8, 1.0]" :key="v" class="gridline" :x1="X(0) - 30" :x2="X(2) + 30" :y1="Y(v)" :y2="Y(v)" />
    <text v-for="v in [0.2, 0.4, 0.6, 0.8, 1.0]" :key="`t${v}`" :x="X(0) - 42" :y="Y(v) + 4" text-anchor="end" font-size="13" class="num">{{ v.toFixed(1) }}</text>
    <text v-for="(s, i) in STAGES" :key="s" :x="X(i)" y="430" text-anchor="middle" font-size="14" class="t-mono">{{ s }}</text>
    <text x="340" y="450" text-anchor="middle" font-size="12.5" fill="#6f7d94">rewriting round (the classifier is trained on T1–T3 pooled)</text>
    <text x="340" y="467" text-anchor="middle" font-size="12.5" fill="#6f7d94">No T0 point: no paraphraser identity exists before the first rewrite.</text>
    <text :transform="`translate(60,${Y(0.6)}) rotate(-90)`" text-anchor="middle" font-size="13.5" fill="#aab5c7">raw macro-F1</text>
    <line :x1="X(0) - 30" :x2="X(2) + 30" :y1="Y(chance)" :y2="Y(chance)" :stroke="C.ink3" stroke-dasharray="5 5" />
    <text :x="X(2) + 36" :y="Y(chance) + 4" font-size="12.5" fill="#6f7d94">uniform guessing {{ chance.toFixed(2) }} (4 classes)</text>

    <g v-for="l in lines" :key="l.k" :class="`g-${l.k}`">
      <line v-for="(v, i) in l.d" :key="`w${i}`" :class="['whisk', l.k === 'length_only' ? 'len' : 'lin']" :x1="X(i)" :x2="X(i)" :y1="Y(v.lo)" :y2="Y(v.hi)" :stroke="l.color" stroke-width="2" />
      <path :class="['mline', l.k === 'length_only' ? 'len' : 'lin']" :data-l="l.L" :d="polyline(l.pts)" fill="none" :stroke="l.color" :stroke-width="l.k === 'tfidf_char' ? 3.2 : 2.4" :stroke-dasharray="l.dash || undefined" stroke-linejoin="round" />
      <circle v-for="(v, i) in l.d" :key="`p${i}`" :class="['mpt', l.k === 'length_only' ? 'len' : 'lin']" :cx="X(i)" :cy="Y(v.f1)" r="5" :fill="l.color"><title>{{ l.label }} {{ STAGES[i] }}: raw macro-F1 {{ v.f1.toFixed(3) }} [{{ v.lo.toFixed(3) }}, {{ v.hi.toFixed(3) }}]</title></circle>
      <text :class="['mlab', l.k === 'length_only' ? 'len' : 'lin']" :x="X(2) + 24" :y="labelY[l.k]" font-size="14" :fill="l.color">{{ l.short }} {{ l.d[2].f1.toFixed(3) }}</text>
    </g>
    <g transform="translate(150,494)"><g class="lennote">
      <text font-size="13.5" fill="#aab5c7">Length alone carries real signal ({{ lines[3].d[0].f1.toFixed(2) }} → {{ lines[3].d[2].f1.toFixed(2) }}), but the linguistic representations reach far higher.</text>
    </g></g>

    <!-- 3 emphasis -->
    <circle class="ring" :cx="X(2)" :cy="Y(char3.f1)" r="13" fill="none" :stroke="C.ink" stroke-width="2" />
    <g :transform="`translate(${X(2) - 250},${Y(char3.f1) - 34})`"><g class="callout">
      <text font-size="15" fill="#eef1f6">char n-grams at T3: <tspan font-weight="700">{{ char3.f1.toFixed(2) }}</tspan> macro-F1</text>
    </g></g>

    <!-- 4 paired bootstrap gains -->
    <g transform="translate(790,40)">
      <text class="gp-head" font-size="15" fill="#eef1f6">T3 − T1, paired article bootstrap</text>
      <text class="gp-head" y="20" font-size="12.5" fill="#6f7d94">raw macro-F1 · 95% CI · same resampled articles for T1 and T3</text>
      <g :transform="`translate(0,${56 + i * 54})`" v-for="(g, i) in gains" :key="g.k"><g class="gp-row">
        <rect width="6" height="34" rx="2" :fill="g.color" :fill-opacity="g.k === 'length_only' ? 0.6 : 1" />
        <text x="16" y="14" font-size="14" :fill="g.color">{{ g.short }}</text>
        <text x="16" y="31" font-size="13" fill="#aab5c7" class="num">{{ fmtSigned(g.g.delta) }} [{{ fmtSigned(g.g.delta_ci_low) }}, {{ fmtSigned(g.g.delta_ci_high) }}]</text>
        <text x="310" y="23" font-size="13.5" fill="#eef1f6" text-anchor="end" class="num">↑ in {{ g.n }} / {{ co.n_datasets }} datasets</text>
      </g></g>
      <g transform="translate(0,290)"><g class="gp-note">
        <text font-size="13" fill="#aab5c7">Length only gains the most in absolute terms</text>
        <text y="18" font-size="13" fill="#aab5c7">({{ fmtSigned(lenGain.delta) }} vs {{ fmtSigned(Math.min(...textGains)) }} to {{ fmtSigned(Math.max(...textGains)) }}), from a far lower level.</text>
      </g></g>
    </g>
    <text x="640" y="530" text-anchor="middle" font-size="12" fill="#6f7d94">All {{ co.n_datasets }} datasets pooled · {{ co.n_texts.toLocaleString() }} rewrites ({{ co.per_round.toLocaleString() }} per round) · {{ co.folds }} article-grouped folds × {{ co.repeats }} repeat · 95% CIs ≤ ±{{ maxHalf.toFixed(3) }}, smaller than the markers</text>
  </svg>
</template>
