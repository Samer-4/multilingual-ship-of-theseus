<script setup lang="ts">
// Slide 9: the RQ2 features, protocol and score (docs/protocol_rq2.md). Articles are the unit of splitting: a held-out
// article takes ALL its texts (every source, paraphraser and round) to the test side. The classifier is trained on
// T0 originals only, then predicts held-out T0 and each paraphraser's T1-T3. The 15 articles are schematic; the
// 7x7 matrix is the ACTUAL full-corpus T0 confusion (char n-grams, shared opening removed, 7 datasets and 5 repeats
// pooled: results.rq2.confusion_T0 <- Sam/results/rq2_attribution/full_confusion.csv), row-normalised.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { results } from '../../data'
import { goldRamp, shuffle } from '../../utils/chart'

const root = ref<HTMLDivElement>()
const A = 15
const folds = shuffle(Array.from({ length: A }, (_, i) => i % 5), 6120)
const testFold = 0
const BX = (a: number) => 120 + a * 36
const RY = (r: number) => 24 + r * 38
const trainIdx = Array.from({ length: A }, (_, a) => a).filter(a => folds[a] !== testFold)
const testIdx = Array.from({ length: A }, (_, a) => a).filter(a => folds[a] === testFold)
const targetX = (a: number) => (folds[a] === testFold ? 600 + testIdx.indexOf(a) * 36 : 120 + trainIdx.indexOf(a) * 36)
const chance = results.rq2.chance

const cm = results.rq2.confusion_T0
const labels: string[] = cm.labels
const rowN = (cm.counts as number[][]).map(r => r.map(v => v / r.reduce((a, b) => a + b, 0)))
const RC = 38
const RX = 940
const RYY = 34

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  // 1 split by article
  for (let a = 0; a < A; a++)
    tl.to(q(`.col-${a}`), { x: targetX(a) - BX(a), duration: 1.0, ease: 'power3.inOut' }, `s0+=${folds[a] === testFold ? 0 : 0.05}`)
  tl.to(q('.zone'), { opacity: 1, duration: 0.5 }, 's0+=0.5')
  tl.to(q('.c1'), { opacity: 1, y: 0, duration: 0.5 }, 's0+=0.6')
  tl.addLabel('s1')
  // 2 train on originals only
  tl.to(q('.train .b0'), { stroke: C.gold, strokeWidth: 2, duration: 0.4, stagger: 0.02 }, 's1')
  tl.to(q('.train .bk'), { opacity: 0.12, duration: 0.5 }, 's1')
  tl.to(q('.c2'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=0.3')
  tl.addLabel('s2')
  // 3 test on held-out originals and every round of rewrites
  for (let r = 0; r < 4; r++)
    tl.to(q(`.test .r${r}`), { stroke: C.ink, strokeWidth: 2, duration: 0.3 }, `s2+=${r * 0.25}`)
  tl.to(q('.c3'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=0.4')
  tl.addLabel('s3')
  // 4 the real score on originals
  tl.to(q('.real'), { opacity: 1, duration: 0.4 }, 's3')
  tl.to(q('.rcell'), { opacity: 1, duration: 0.25, stagger: { each: 0.012, grid: [7, 7], from: 'start' } }, 's3+=0.2')
  tl.to(q('.rdiag'), { opacity: 1, duration: 0.4 }, 's3+=0.9')
  tl.to(q('.score'), { opacity: 1, y: 0, duration: 0.6 }, 's3+=1.0')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.zone, .real, .rcell, .rdiag'), { opacity: 0 })
    gsap.set(q('.cap, .score'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="cp">
    <svg viewBox="0 0 1280 544" width="1280" height="544" class="svg">
      <text v-for="r in 4" :key="r" x="100" :y="RY(r - 1) + 20" font-size="14" class="t-mono" text-anchor="end">T{{ r - 1 }}</text>
      <rect class="zone" x="584" y="10" width="140" height="172" rx="6" fill="none" :stroke="C.rule" stroke-dasharray="4 4" />
      <text class="zone" x="654" y="202" text-anchor="middle" font-size="13" fill="#aab5c7">held-out articles</text>
      <text class="zone" x="120" y="202" font-size="13" fill="#aab5c7">training articles</text>
      <g v-for="a in A" :key="a" :class="[`col-${a - 1}`, folds[a - 1] === testFold ? 'test' : 'train']">
        <!-- T0: 7 sources -->
        <g :transform="`translate(${BX(a - 1)},${RY(0)})`">
          <rect v-for="s in 7" :key="s" :x="(s - 1) * 4.3" y="0" width="3.6" height="30" :fill="C.ivory" :fill-opacity="0.45 + 0.07 * s" />
          <rect class="b0 r0" x="-2" y="-2" width="34" height="34" rx="3" fill="none" stroke="transparent" />
        </g>
        <!-- T1-T3: 4 paraphrasers -->
        <g v-for="r in 3" :key="r" class="bk" :transform="`translate(${BX(a - 1)},${RY(r)})`">
          <rect v-for="(p, k) in PARA_ORDER" :key="p" :x="(k % 2) * 15.5" :y="Math.floor(k / 2) * 15.5" width="14.5" height="14.5" :fill="PARAPHRASERS[p].color" fill-opacity="0.85" />
          <rect :class="`r${r}`" x="-2" y="-2" width="34" height="34" rx="3" fill="none" stroke="transparent" />
        </g>
      </g>

      <!-- actual T0 confusion, full corpus -->
      <g class="real">
        <text :x="RX - 92" y="16" font-size="14" class="t-ink">Originals: true source → predicted source</text>
        <text v-for="(l, j) in labels" :key="`rc${j}`" :transform="`translate(${RX + j * RC + RC / 2 - 4},${RYY + 7 * RC + 10}) rotate(55)`" font-size="11" fill="#aab5c7">{{ l }}</text>
        <text v-for="(l, i) in labels" :key="`rr${i}`" :x="RX - 8" :y="RYY + i * RC + RC / 2 + 4" text-anchor="end" font-size="11.5" fill="#aab5c7">{{ l }}</text>
      </g>
      <template v-for="(row, i) in rowN" :key="`rn${i}`">
        <g v-for="(v, j) in row" :key="j" :transform="`translate(${RX + j * RC},${RYY + i * RC})`">
          <rect class="rcell" :width="RC - 3" :height="RC - 3" rx="2" :fill="goldRamp(v / 0.75)"><title>true {{ labels[i] }} → predicted {{ labels[j] }}: {{ cm.counts[i][j] }} ({{ (v * 100).toFixed(0) }}% of row)</title></rect>
          <text v-if="i === j" class="rdiag num" :x="(RC - 3) / 2" :y="RC / 2 + 3" text-anchor="middle" font-size="11" :fill="v > 0.4 ? '#0c1424' : '#eef1f6'">{{ (v * 100).toFixed(0) }}</text>
        </g>
      </template>
    </svg>
    <div class="caps">
      <div class="cap c1"><b>Split by article:</b> all texts of an article stay on one side.</div>
      <div class="cap c2"><b class="gold">Train on originals only:</b> the classifier never sees a rewrite.
        <div class="sub">logistic regression on character n-grams (2–5-letter pieces, TF-IDF) · also word n-grams, 187 style rates and a length-only control</div></div>
      <div class="cap c3"><b>Test on unseen articles:</b> their originals and every paraphrase round.
        <div class="sub">5 folds × 5 repeats · a separate classifier for each dataset</div></div>
    </div>
    <div class="score">
      <div class="s1">macro-F1 <b class="num">{{ cm.macro_f1_pooled.toFixed(2) }}</b> on originals · chance {{ chance.toFixed(2) }}</div>
      <div class="s2">macro-F1 averages the F1 of the 7 sources, so every source counts equally.</div>
    </div>
  </div>
</template>

<style scoped>
.cp { position: absolute; inset: 0; }
.svg { position: absolute; left: 0; top: 0; }
.caps { position: absolute; left: 120px; top: 232px; width: 640px; }
.cap { font-size: 18px; color: var(--ink2); margin-bottom: 14px; }
.cap b { color: var(--ink); font-weight: 600; }
.cap b.gold { color: var(--gold); }
.sub { font-size: 13.5px; color: var(--ink3); margin-top: 4px; }
.score { position: absolute; left: 120px; top: 430px; width: 1100px; }
.s1 { font-size: 22px; color: var(--ink); font-family: var(--serif); }
.s1 b { color: var(--gold); font-weight: 600; font-size: 30px; }
.s2 { font-size: 15px; color: var(--ink2); margin-top: 4px; }
</style>
