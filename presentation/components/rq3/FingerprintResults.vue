<script setup lang="ts">
// Slide 14: RQ3 results on the MATCHED XSUM cohort (178 documents, 31 articles; 2,136 paraphrase texts), not the full
// corpus. Paraphraser identification macro-F1 by round for each model, the length-only control, the cross-round
// matrix and per-class F1. All values from results.json (Sam/results/rq3_fingerprint/*.csv).
import { computed, ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { results, rq3Main } from '../../data'
import { goldRamp, linear, polyline, segLen } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const STAGES = ['T1', 'T2', 'T3']
const X = (i: number) => 130 + i * 140
const Y = linear([0.2, 0.8], [380, 40])
const MODELS = [
  { k: 'stylometric', label: 'stylometric', color: C.gold, dash: '' },
  { k: 'tfidf_char', label: 'char n-grams', color: C.sky, dash: '' },
  { k: 'tfidf_word', label: 'word n-grams', color: C.ink2, dash: '' },
  { k: 'length_only', label: 'length only', color: C.ink3, dash: '6 5' },
]
const lines = computed(() => MODELS.map((m) => {
  const d = STAGES.map(s => rq3Main(m.k).find(x => x.stage === s)!)
  const pts = d.map((v, i) => [X(i), Y(v.f1)] as [number, number])
  return { ...m, d, pts, L: segLen(pts[0], pts[1]) + segLen(pts[1], pts[2]) }
}))
const labelY = computed(() => {
  const ls = lines.value.map(l => ({ k: l.k, y: l.pts[2][1] + 4 })).sort((a, b) => a.y - b.y)
  for (let i = 1; i < ls.length; i++)
    if (ls[i].y - ls[i - 1].y < 16) ls[i].y = ls[i - 1].y + 16
  return Object.fromEntries(ls.map(l => [l.k, l.y]))
})
const chance = results.rq3.meta.paraphrase.chance
const sty = lines.value[0].d
const len = lines.value[3].d
const addOverLen = STAGES.map((_, i) => sty[i].f1 - len[i].f1)
const cr = results.rq3.cross_round.stylometric
const CELL = 74
const HX = 600
const HY = 70
const pc = results.rq3.per_class.stylometric
const BW = 230
const fam = results.rq3.family_difference.find((r: any) => r.model === 'stylometric')
const famChar = results.rq3.family_difference.find((r: any) => r.model === 'tfidf_char')
const n = results.rq3.cohort

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.mline'), { strokeDashoffset: 0, duration: 1.1, stagger: 0.1, ease: 'power1.inOut' }, 's0')
  tl.to(q('.whisk, .mpt'), { opacity: 1, duration: 0.4, stagger: 0.01 }, 's0+=0.6')
  tl.to(q('.mlab'), { opacity: 1, duration: 0.4 }, 's0+=1.0')
  tl.addLabel('s1')
  tl.to(q('.m-tfidf_char, .m-tfidf_word'), { opacity: 0.3, duration: 0.4 }, 's1')
  tl.to(q('.lgap'), { opacity: 1, duration: 0.5 }, 's1+=0.2')
  tl.to(q('.gapnote'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=0.3')
  tl.addLabel('s2')
  tl.to(q('.m-tfidf_char, .m-tfidf_word'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.lgap'), { opacity: 0, duration: 0.4 }, 's2')
  tl.to(q('.gapnote'), { opacity: 0.35, duration: 0.4 }, 's2')
  tl.to(q('.hm-lab'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.hm-cell'), { opacity: 1, scale: 1, duration: 0.35, stagger: { each: 0.06, grid: [3, 3], from: 'start' } }, 's2+=0.2')
  tl.to(q('.hm-ring'), { opacity: 1, duration: 0.4 }, 's2+=0.9')
  tl.to(q('.hm-note'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=1.0')
  tl.addLabel('s3')
  tl.to(q('.pc-head'), { opacity: 1, duration: 0.4 }, 's3')
  tl.to(q('.pc-bar'), { scaleX: 1, duration: 0.7, stagger: 0.1, ease: 'power3.out' }, 's3+=0.1')
  tl.to(q('.pc-val'), { opacity: 1, duration: 0.3, stagger: 0.1 }, 's3+=0.5')
  tl.to(q('.fam'), { opacity: 1, y: 0, duration: 0.5 }, 's3+=0.9')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    q('.mline').forEach((p: any) => { const L = Number(p.dataset.l); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
    gsap.set(q('.whisk, .mpt, .mlab, .lgap, .hm-lab, .hm-ring, .pc-head, .pc-val'), { opacity: 0 })
    gsap.set(q('.gapnote, .hm-note, .fam'), { opacity: 0, y: 8 })
    gsap.set(q('.hm-cell'), { opacity: 0, scale: 0.5, transformOrigin: '50% 50%' })
    gsap.set(q('.pc-bar'), { scaleX: 0, transformOrigin: '0% 50%' })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- A: macro-F1 by round -->
    <text x="72" y="18" font-size="14" fill="#eef1f6">Which paraphraser wrote it? macro-F1 by round</text>
    <line v-for="v in [0.2, 0.4, 0.6, 0.8]" :key="v" class="gridline" :x1="X(0) - 20" :x2="X(2) + 20" :y1="Y(v)" :y2="Y(v)" />
    <text v-for="v in [0.2, 0.4, 0.6, 0.8]" :key="`t${v}`" :x="X(0) - 30" :y="Y(v) + 4" text-anchor="end" font-size="12" class="num">{{ v.toFixed(1) }}</text>
    <text v-for="(s, i) in STAGES" :key="s" :x="X(i)" y="402" text-anchor="middle" font-size="13" class="t-mono">{{ s }}</text>
    <line :x1="X(0) - 20" :x2="X(2) + 20" :y1="Y(chance)" :y2="Y(chance)" :stroke="C.ink3" stroke-dasharray="5 5" />
    <text :x="X(2) + 26" :y="Y(chance) + 4" font-size="12" fill="#6f7d94">chance {{ chance.toFixed(2) }}</text>
    <!-- stylometric vs length gap -->
    <g class="lgap">
      <line v-for="(s, i) in STAGES" :key="`g${s}`" :x1="X(i)" :x2="X(i)" :y1="Y(sty[i].f1) + 6" :y2="Y(len[i].f1) - 6" :stroke="C.gold" stroke-width="5" stroke-opacity="0.35" />
    </g>
    <g v-for="l in lines" :key="l.k" :class="`m-${l.k}`">
      <line v-for="(v, i) in l.d" :key="`w${i}`" class="whisk" :x1="X(i)" :x2="X(i)" :y1="Y(v.lo)" :y2="Y(v.hi)" :stroke="l.color" stroke-width="1.4" />
      <path class="mline" :data-l="l.L" :d="polyline(l.pts)" fill="none" :stroke="l.color" stroke-width="2.4" :stroke-dasharray="l.dash || undefined" />
      <circle v-for="(v, i) in l.d" :key="`p${i}`" class="mpt" :cx="X(i)" :cy="Y(v.f1)" r="4.5" :fill="l.color"><title>{{ l.label }} {{ STAGES[i] }}: {{ v.f1.toFixed(3) }} [{{ v.lo.toFixed(3) }}, {{ v.hi.toFixed(3) }}]</title></circle>
      <text class="mlab" :x="X(2) + 26" :y="labelY[l.k]" font-size="13" fill="#aab5c7">{{ l.label }} {{ l.d[2].f1.toFixed(2) }}</text>
    </g>
    <g transform="translate(72,432)"><g class="gapnote">
      <text font-size="14" fill="#eef1f6">Length alone already reaches {{ len[0].f1.toFixed(2) }}–{{ len[2].f1.toFixed(2) }}.</text>
      <text y="20" font-size="14" fill="#aab5c7">Style features add +{{ Math.min(...addOverLen).toFixed(2) }} to +{{ Math.max(...addOverLen).toFixed(2) }} on top of it.</text>
    </g></g>

    <!-- B: cross-round -->
    <text class="hm-lab" :x="HX" y="18" font-size="14" fill="#eef1f6">Train on one round, test on each</text>
    <text class="hm-lab" :x="HX" y="36" font-size="12" fill="#6f7d94">stylometric model · macro-F1</text>
    <text v-for="(s, j) in STAGES" :key="`ht${s}`" class="hm-lab t-mono" :x="HX + 60 + j * CELL + CELL / 2" :y="HY + 4" text-anchor="middle" font-size="12.5">test {{ s }}</text>
    <text v-for="(s, i) in STAGES" :key="`hr${s}`" class="hm-lab t-mono" :x="HX + 52" :y="HY + 20 + i * CELL + CELL / 2" text-anchor="end" font-size="12.5">train {{ s }}</text>
    <template v-for="(tr, i) in STAGES" :key="`hrow${tr}`">
      <g v-for="(te, j) in STAGES" :key="te" :transform="`translate(${HX + 60 + j * CELL},${HY + 14 + i * CELL})`">
        <g class="hm-cell">
          <rect :width="CELL - 4" :height="CELL - 4" rx="3" :fill="goldRamp((cr[tr][te].f1 - 0.55) / 0.25)"><title>train {{ tr }} → test {{ te }}: {{ cr[tr][te].f1.toFixed(3) }} [{{ cr[tr][te].lo.toFixed(3) }}, {{ cr[tr][te].hi.toFixed(3) }}]</title></rect>
          <text :x="(CELL - 4) / 2" :y="CELL / 2 + 2" text-anchor="middle" font-size="16" class="num" :fill="cr[tr][te].f1 > 0.7 ? '#0c1424' : '#eef1f6'">{{ cr[tr][te].f1.toFixed(2) }}</text>
        </g>
      </g>
    </template>
    <rect class="hm-ring" :x="HX + 60 + 2 * CELL - 3" :y="HY + 11" :width="CELL + 2" :height="CELL + 2" rx="5" fill="none" :stroke="C.ink" stroke-width="2" />
    <rect class="hm-ring" :x="HX + 60 - 3" :y="HY + 11" :width="CELL + 2" :height="CELL + 2" rx="5" fill="none" :stroke="C.ink3" stroke-width="2" stroke-dasharray="3 3" />
    <g :transform="`translate(${HX},${HY + 270})`"><g class="hm-note">
      <text font-size="14" fill="#eef1f6">Trained on T1, it scores higher on T3</text>
      <text y="20" font-size="14" fill="#aab5c7">({{ cr.T1.T3.f1.toFixed(2) }} vs {{ cr.T1.T1.f1.toFixed(2) }}): the same fingerprint, stronger.</text>
    </g></g>

    <!-- C: per class -->
    <text class="pc-head" x="960" y="18" font-size="14" fill="#eef1f6">F1 per paraphraser</text>
    <text class="pc-head" x="960" y="36" font-size="12" fill="#6f7d94">stylometric · pooled T1–T3</text>
    <g v-for="(p, i) in PARA_ORDER" :key="p" :transform="`translate(960,${72 + i * 52})`">
      <text class="pc-head" y="0" font-size="13.5" fill="#aab5c7">{{ PARAPHRASERS[p].label }}</text>
      <rect y="8" :width="BW" height="14" rx="2" :fill="C.grid" />
      <rect class="pc-bar" y="8" :width="pc[p].f1 * BW" height="14" rx="2" :fill="PARAPHRASERS[p].color" />
      <text class="pc-val num" :x="pc[p].f1 * BW + 8" y="20" font-size="13.5" fill="#eef1f6">{{ pc[p].f1.toFixed(2) }}</text>
    </g>
    <g transform="translate(960,300)"><g class="fam">
      <text font-size="13" fill="#aab5c7">vs round-trip translators (chance-corrected):</text>
      <text y="19" font-size="13" fill="#aab5c7">stylometric +{{ fam.difference.toFixed(2) }} [{{ fam.lo.toFixed(2) }}, {{ fam.hi.toFixed(2) }}]</text>
      <text y="38" font-size="13" fill="#aab5c7">char n-grams {{ famChar.difference.toFixed(2) }} [{{ famChar.lo.toFixed(2) }}, {{ famChar.hi.toFixed(2) }}]</text>
    </g></g>
    <text x="72" y="520" font-size="12.5" fill="#6f7d94">Matched XSum cohort: {{ n.documents }} documents · {{ n.articles }} articles · {{ results.rq3.pool_texts.paraphrase.toLocaleString() }} rewritten texts · 5 folds × 5 shufflings · 95% article-bootstrap CIs (≈ ±0.04). Full-corpus RQ3 has not been run yet.</text>
  </svg>
</template>
