<script setup lang="ts">
// RQ3 slide C: held-out feature-family permutation importance of the STYLOMETRIC classifier (extended analysis
// step 5, full_ext_permutation_importance.csv; all 7 datasets, T1-T3 pooled, mean of 5 shuffles). The 6 x 17 matrix,
// its colours and the per-row predictions are ILLUSTRATIVE; the scores and the bar chart are actual. As in the
// implementation (rq3_full_extended.fold_job), a family's columns are shuffled jointly across the held-out texts:
// each document's POS block moves as one piece to another document.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, markerPath, PARAPHRASERS } from '../../theme/tokens'
import type { ParaKey } from '../../theme/tokens'
import { rq3Full } from '../../data'
import { linear, rng } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const perm = rq3Full.permutation as any[]
const pos = perm.find(p => p.family === 'part-of-speech rates')
const SHOW = perm.slice(0, 7)
const REST = perm.slice(7)
const NAME: Record<string, string> = {
  'part-of-speech rates': 'POS tags', 'dependency-label rates': 'Dependency labels', 'function words': 'Function words',
  'punctuation (ASCII)': 'Punctuation', 'word length and lexical diversity': 'Word length / lexical diversity',
  'typography (curly quotes, long dashes)': 'Typography (curly quotes, dashes)', 'sentence length': 'Sentence length',
  'syntactic distance and depth': 'Syntactic distance and depth', 'capitalisation': 'Capitalisation',
}
// illustrative matrix
const FAM = [{ k: 'POS', n: 4 }, { k: 'DEP', n: 4 }, { k: 'FUNC', n: 4 }, { k: 'PUNCT', n: 3 }, { k: 'LEN', n: 2 }]
const CW = 22
const MX = 150
const MY = 70
const RH = 44
const famX = FAM.map((_, i) => MX + FAM.slice(0, i).reduce((s, f) => s + f.n * CW + 10, 0))
const TRUE: ParaKey[] = ['chatgpt', 'palm', 'dipper', 'pegasus', 'chatgpt', 'dipper']
const BEFORE: ParaKey[] = ['chatgpt', 'palm', 'dipper', 'pegasus', 'chatgpt', 'pegasus']
const AFTER: ParaKey[] = ['palm', 'palm', 'chatgpt', 'pegasus', 'chatgpt', 'pegasus']
const PERM = [3, 0, 5, 1, 4, 2] // row i's POS block moves to row PERM[i]
const r = rng(31)
const cell = TRUE.map(() => FAM.map(f => Array.from({ length: f.n }, () => 0.25 + 0.7 * r())))
const BX = 905
const BWID = 262
const xb = linear([0, 0.32], [0, BWID])
// the method in four steps, lit one per click (step k lights at click k)
const RECIPE = ['a trained classifier scores held-out documents', 'shuffle one feature family', 'score again',
  'bigger drop = more reliance']
const RX = [64, 400, 612, 731]

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  // 1 the trained classifier predicts held-out documents
  tl.to(q('.rc-1'), { opacity: 1, duration: 0.4 }, 's0')
  tl.to(q('.flow'), { strokeDashoffset: 0, duration: 0.5 }, 's0')
  tl.to(q('.flow-head'), { opacity: 1, duration: 0.2 }, 's0+=0.4')
  tl.to(q('.pb'), { opacity: 1, duration: 0.3, stagger: 0.08 }, 's0+=0.3')
  tl.to(q('.score0'), { opacity: 1, y: 0, duration: 0.5 }, 's0+=0.6')
  tl.addLabel('s1')
  // 2 shuffle the POS family across documents (each document's block moves as one piece)
  tl.to(q('.rc-2'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.posframe'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(q('.shuf-note'), { opacity: 1, duration: 0.4 }, 's1+=0.2')
  TRUE.forEach((_, i) => tl.to(q(`.posrow-${i}`), { y: (PERM[i] - i) * RH, duration: 1.0, ease: 'power2.inOut' }, 's1+=0.5'))
  tl.addLabel('s2')
  // 3 performance drops
  tl.to(q('.rc-3'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.pb'), { opacity: 0, duration: 0.3 }, 's2')
  tl.to(q('.pa'), { opacity: 1, duration: 0.3, stagger: 0.08 }, 's2+=0.2')
  tl.to(q('.score0'), { opacity: 0.4, duration: 0.4 }, 's2+=0.4')
  tl.to(q('.score1'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=0.6')
  tl.addLabel('s3')
  // 4 every family, ranked
  tl.to(q('.rc-4'), { opacity: 1, duration: 0.4 }, 's3')
  tl.to(q('.mat'), { opacity: 0.3, duration: 0.5 }, 's3')
  tl.to(q('.b-head, .b-track'), { opacity: 1, duration: 0.4 }, 's3')
  tl.to(q('.bar'), { scaleX: 1, duration: 0.7, stagger: 0.07, ease: 'power3.out' }, 's3+=0.15')
  tl.to(q('.b-lab, .b-val, .b-rng'), { opacity: 1, duration: 0.3, stagger: 0.04 }, 's3+=0.4')
  tl.to(q('.b-note'), { opacity: 1, y: 0, duration: 0.5 }, 's3+=0.9')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.pb, .pa, .posframe, .shuf-note, .b-head, .b-track, .b-lab, .b-val, .b-rng, .flow-head'), { opacity: 0 })
    gsap.set(q('.rc'), { opacity: 0.28 })
    gsap.set(q('.score0, .score1, .b-note'), { opacity: 0, y: 8 })
    gsap.set(q('.bar'), { scaleX: 0, transformOrigin: '0% 50%' })
    q('.flow').forEach((p: any) => { const L = p.getTotalLength(); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <g class="mat">
      <text x="64" y="20" font-size="14" fill="#eef1f6">Held-out documents × stylometric features</text>
      <text x="64" y="38" font-size="12" fill="#6f7d94">illustrative values and predictions; the scores below are actual</text>
      <text v-for="(f, i) in FAM" :key="f.k" :x="famX[i] + (f.n * CW) / 2" :y="MY - 8" text-anchor="middle" font-size="12" class="t-mono" :fill="f.k === 'POS' ? '#f2c14e' : '#aab5c7'">{{ f.k }}</text>
      <!-- rows: true paraphraser (hidden from the model) -->
      <g v-for="(t, i) in TRUE" :key="`row${i}`" :transform="`translate(0,${MY + i * RH})`">
        <path :d="markerPath(PARAPHRASERS[t].marker, 6)" :transform="`translate(${MX - 30},${CW / 2})`" :fill="PARAPHRASERS[t].color" />
        <text :x="MX - 46" :y="CW / 2 + 4" font-size="11" text-anchor="end" fill="#6f7d94">doc {{ i + 1 }}</text>
        <template v-for="(f, j) in FAM" :key="f.k">
          <g v-if="f.k !== 'POS'">
            <rect v-for="c in f.n" :key="c" :x="famX[j] + (c - 1) * CW" y="0" :width="CW - 3" :height="CW" rx="2" :fill="C.sky" :fill-opacity="cell[i][j][c - 1] * 0.75" />
          </g>
        </template>
      </g>
      <!-- the POS blocks: one group per document, moved as a whole by the shuffle -->
      <g :transform="`translate(0,${MY + i * RH})`" v-for="(t, i) in TRUE" :key="`pos${i}`"><g :class="`posrow-${i}`">
        <rect v-for="c in 4" :key="c" :x="famX[0] + (c - 1) * CW" y="0" :width="CW - 3" :height="CW" rx="2" :fill="C.gold" :fill-opacity="cell[i][0][c - 1] * 0.8" />
        <path :d="markerPath(PARAPHRASERS[t].marker, 3)" :transform="`translate(${famX[0] + 4 * CW + 1},${CW / 2})`" :fill="PARAPHRASERS[t].color" fill-opacity="0.9" />
      </g></g>
      <rect class="posframe" :x="famX[0] - 5" :y="MY - 6" :width="4 * CW + 10" :height="TRUE.length * RH - RH + CW + 12" rx="4" fill="none" :stroke="C.gold" stroke-width="2" />
      <g class="shuf-note" :transform="`translate(${famX[0] - 4},${MY + TRUE.length * RH + 6})`">
        <text font-size="12.5" fill="#f2c14e">shuffle the POS columns across documents, together</text>
        <text y="16" font-size="12" fill="#6f7d94">(small marker = whose POS values they were); every other column stays</text>
      </g>
      <!-- model and predictions -->
      <path class="flow" :d="`M${famX[4] + 2 * CW + 6},${MY + 2.5 * RH} L${famX[4] + 2 * CW + 40},${MY + 2.5 * RH}`" fill="none" :stroke="C.ink2" stroke-width="1.6" />
      <path class="flow-head" :d="`M${famX[4] + 2 * CW + 38},${MY + 2.5 * RH - 5} L${famX[4] + 2 * CW + 47},${MY + 2.5 * RH} L${famX[4] + 2 * CW + 38},${MY + 2.5 * RH + 5}Z`" :fill="C.ink2" />
      <text :x="famX[4] + 2 * CW + 52" :y="MY - 8" font-size="12" fill="#aab5c7">prediction</text>
      <g v-for="(t, i) in TRUE" :key="`pr${i}`" :transform="`translate(${famX[4] + 2 * CW + 70},${MY + i * RH + CW / 2})`">
        <g class="pb">
          <path :d="markerPath(PARAPHRASERS[BEFORE[i]].marker, 6)" :fill="PARAPHRASERS[BEFORE[i]].color" />
          <text x="16" y="5" font-size="14" :fill="BEFORE[i] === t ? '#8fd3b8' : '#e57373'">{{ BEFORE[i] === t ? '✓' : '✗' }}</text>
        </g>
        <g class="pa">
          <path :d="markerPath(PARAPHRASERS[AFTER[i]].marker, 6)" :fill="PARAPHRASERS[AFTER[i]].color" />
          <text x="16" y="5" font-size="14" :fill="AFTER[i] === t ? '#8fd3b8' : '#e57373'">{{ AFTER[i] === t ? '✓' : '✗' }}</text>
        </g>
      </g>
      <g :transform="`translate(64,${MY + TRUE.length * RH + 62})`">
        <g class="score0">
          <text font-size="15" fill="#eef1f6">raw macro-F1 on the held-out folds: <tspan font-weight="700">{{ pos.baseline.toFixed(3) }}</tspan></text>
        </g>
        <g transform="translate(0,24)"><g class="score1">
          <text font-size="15" fill="#f2c14e">with POS shuffled: <tspan font-weight="700">{{ pos.permuted.toFixed(3) }}</tspan> (drop {{ pos.drop.toFixed(3) }})</text>
        </g></g>
      </g>
    </g>

    <!-- the method, step by step -->
    <g v-for="(t, k) in RECIPE" :key="t" :transform="`translate(${RX[k]},516)`"><g :class="['rc', `rc-${k + 1}`]">
      <circle cx="9" cy="-4" r="9" fill="none" :stroke="C.gold" stroke-width="1.4" />
      <text x="9" y="0.5" text-anchor="middle" font-size="11.5" class="num" fill="#f2c14e">{{ k + 1 }}</text>
      <text x="24" y="0" font-size="13" fill="#eef1f6">{{ t }}</text>
      <text v-if="k < 3" :x="RX[k + 1] - RX[k] - 19" y="0" font-size="13" fill="#6f7d94">→</text>
    </g></g>

    <!-- 4 ranked families (actual) -->
    <g :transform="`translate(${BX},24)`">
      <text class="b-head" x="-200" font-size="15" fill="#eef1f6">Drop in raw macro-F1 when a family is shuffled</text>
      <text class="b-head" x="-200" y="20" font-size="12.5" fill="#6f7d94">stylometric classifier · held-out folds · T1–T3 pooled · 7 datasets · mean of 5 shuffles</text>
      <g v-for="(f, i) in SHOW" :key="f.family" :transform="`translate(0,${50 + i * 50})`">
        <text class="b-lab" x="-12" y="15" text-anchor="end" font-size="13.5" :fill="i === 0 ? '#f2c14e' : '#aab5c7'">{{ NAME[f.family] }}</text>
        <text class="b-lab" x="-12" y="30" text-anchor="end" font-size="11" fill="#6f7d94">{{ f.n_features }} features</text>
        <rect class="b-track" x="0" y="4" :width="BWID" height="18" rx="2" :fill="C.grid" />
        <rect class="bar" x="0" y="4" :width="xb(f.drop)" height="18" rx="2" :fill="i === 0 ? C.gold : C.sky" :fill-opacity="i === 0 ? 1 : 0.8" />
        <line class="b-rng" :x1="xb(f.ds_min)" :x2="xb(f.ds_max)" y1="13" y2="13" :stroke="C.ink" stroke-width="1.4" stroke-opacity="0.7" />
        <text class="b-val num" :x="xb(Math.max(f.drop, f.ds_max)) + 8" y="18" font-size="14" fill="#eef1f6">{{ f.drop.toFixed(3) }}</text>
      </g>
      <g :transform="`translate(-200,${50 + SHOW.length * 50 + 6})`"><g class="b-note">
        <text font-size="12.5" fill="#aab5c7">Thin line: range over the 7 datasets. Also shuffled:</text>
        <text y="17" font-size="12.5" fill="#aab5c7">{{ REST.map(f => `${NAME[f.family].toLowerCase()} ${f.drop.toFixed(3)}`).join(' · ') }}</text>
        <text y="38" font-size="12.5" fill="#6f7d94">Explains the stylometric classifier only: predictive reliance,</text>
        <text y="55" font-size="12.5" fill="#6f7d94">not causation. Families overlap, so the drops do not add up.</text>
      </g></g>
    </g>
  </svg>
</template>
