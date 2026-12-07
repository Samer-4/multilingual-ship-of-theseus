<script setup lang="ts">
// Slide 10: the RQ2 protocol (docs/protocol_rq2.md). Articles are the unit of splitting: a held-out article takes
// ALL its texts (every source, rewriter and round) to the test side. The classifier is trained on T0 originals only,
// then predicts held-out T0 and each paraphraser's T1-T3. 15 articles and the probability bars are schematic.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, PARA_ORDER, PARAPHRASERS, SOURCES } from '../../theme/tokens'
import { results } from '../../data'
import { shuffle } from '../../utils/chart'
import Tex from '../core/Tex.vue'

const root = ref<HTMLDivElement>()
const A = 15
const folds = shuffle(Array.from({ length: A }, (_, i) => i % 5), 6120)
const testFold = 0
const BX = (a: number) => 150 + a * 40
const RY = (r: number) => 34 + r * 40
const trainIdx = Array.from({ length: A }, (_, a) => a).filter(a => folds[a] !== testFold)
const testIdx = Array.from({ length: A }, (_, a) => a).filter(a => folds[a] === testFold)
// after the split: train columns close ranks on the left, test columns move to a held-out zone
const targetX = (a: number) => (folds[a] === testFold ? 870 + testIdx.indexOf(a) * 40 : 150 + trainIdx.indexOf(a) * 40)
const probs = [0.07, 0.05, 0.04, 0.06, 0.6, 0.08, 0.1] // illustrative softmax output
const chance = results.rq2.chance

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.foldtag'), { opacity: 1, duration: 0.4, stagger: 0.02 }, 's0')
  for (let a = 0; a < A; a++)
    tl.to(q(`.col-${a}`), { x: targetX(a) - BX(a), duration: 1.0, ease: 'power3.inOut' }, `s0+=${0.5 + (folds[a] === testFold ? 0 : 0.05)}`)
  tl.to(q('.zone'), { opacity: 1, duration: 0.5 }, 's0+=0.9')
  tl.addLabel('s1')
  tl.to(q('.train .b0'), { stroke: C.gold, strokeWidth: 2, duration: 0.4, stagger: 0.02 }, 's1')
  tl.to(q('.train .bk'), { opacity: 0.12, duration: 0.5 }, 's1')
  tl.to(q('.flow'), { strokeDashoffset: 0, duration: 0.8 }, 's1+=0.3')
  tl.to(q('.model'), { opacity: 1, y: 0, duration: 0.6 }, 's1+=0.4')
  tl.addLabel('s2')
  // predict: the bars first, then the formula that produces them
  for (let r = 0; r < 4; r++)
    tl.to(q(`.test .r${r}`), { stroke: C.ink, strokeWidth: 2, duration: 0.3 }, `s2+=${r * 0.3}`)
  tl.to(q('.flow2'), { strokeDashoffset: 0, duration: 0.6 }, 's2+=0.2')
  tl.to(q('.pbar'), { scaleX: 1, duration: 0.5, stagger: 0.05 }, 's2+=0.6')
  tl.to(q('.plab, .ptitle'), { opacity: 1, duration: 0.4 }, 's2+=0.6')
  tl.to(q('.pwin'), { opacity: 1, duration: 0.3 }, 's2+=1.2')
  tl.to(q('.mtex'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=1.4')
  tl.addLabel('s3')
  // repeat: 5 folds x 5 shufflings
  tl.to(q('.repeat, .gridlab'), { opacity: 1, y: 0, duration: 0.5 }, 's3')
  tl.to(q('.gcell'), { opacity: 1, duration: 0.12, stagger: 0.04 }, 's3+=0.2')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.foldtag, .zone, .plab, .ptitle, .pwin, .gcell, .gridlab'), { opacity: 0 })
    gsap.set(q('.model, .repeat, .mtex'), { opacity: 0, y: 10 })
    q('.flow, .flow2').forEach((p: any) => { const L = p.getTotalLength(); gsap.set(p, { strokeDasharray: `${L} ${L + 8}`, strokeDashoffset: L + 4 }) })
    gsap.set(q('.pbar'), { scaleX: 0, transformOrigin: '0% 50%' })
  },
})
</script>

<template>
  <div ref="root" class="cp">
    <svg viewBox="0 0 1280 544" width="1280" height="544" class="svg">
      <text v-for="r in 4" :key="r" x="100" :y="RY(r - 1) + 20" font-size="14" class="t-mono" text-anchor="end">T{{ r - 1 }}</text>
      <rect class="zone" x="852" y="18" width="156" height="182" rx="6" fill="none" :stroke="C.rule" stroke-dasharray="4 4" />
      <text class="zone" x="930" y="222" text-anchor="middle" font-size="13" fill="#aab5c7">held-out articles</text>
      <text class="zone" x="150" y="222" font-size="13" fill="#aab5c7">training articles</text>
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
        <text class="foldtag num" :x="BX(a - 1) + 15" y="196" text-anchor="middle" font-size="11" fill="#6f7d94">f{{ folds[a - 1] + 1 }}</text>
      </g>
      <!-- training flow -->
      <path class="flow" d="M420,232 C420,262 420,262 420,286" fill="none" :stroke="C.gold" stroke-width="2" />
      <path class="flow2" d="M640,318 C780,318 860,300 930,232" fill="none" :stroke="C.ink2" stroke-width="1.6" />
      <!-- illustrative prediction -->
      <text class="ptitle" x="1050" y="30" font-size="13" fill="#aab5c7">p(source | held-out text)</text>
      <text class="ptitle" x="1050" y="46" font-size="11" fill="#6f7d94">illustrative output</text>
      <g v-for="(s, i) in SOURCES" :key="s" :transform="`translate(1050,${62 + i * 22})`">
        <text class="plab" x="0" y="11" font-size="12" fill="#aab5c7">{{ s }}</text>
        <rect class="pbar" x="78" y="2" :width="probs[i] * 140" height="12" rx="2" :fill="i === 4 ? C.gold : C.sky" fill-opacity="0.85" />
      </g>
      <text class="pwin" x="1128" :y="62 + 7 * 22 + 8" font-size="11.5" fill="#f2c14e">highest = the prediction</text>
      <!-- 5 folds x 5 shufflings -->
      <text class="gridlab" x="1050" y="262" font-size="12" fill="#aab5c7">25 train/test splits</text>
      <text class="gridlab" x="1050" y="278" font-size="11" fill="#6f7d94">5 folds × 5 shufflings</text>
      <g v-for="k in 25" :key="`g${k}`" class="gcell">
        <rect :x="1050 + ((k - 1) % 5) * 22" :y="290 + Math.floor((k - 1) / 5) * 22" width="18" height="18" rx="3" :fill="C.ivory" fill-opacity="0.12" :stroke="C.rule" />
        <rect :x="1050 + ((k - 1) % 5) * 22 + 3" :y="290 + Math.floor((k - 1) / 5) * 22 + 3" width="12" height="12" rx="2" fill="none" :stroke="C.ink2" stroke-dasharray="2 2" />
      </g>
    </svg>
    <div class="model">
      <div class="mtitle">Logistic regression, trained on <b>T0 originals only</b></div>
      <div class="mplain">It learns one weight per feature for each of the 7 sources.</div>
      <div class="mtex">
        <Tex :expr="`p(y{=}k\\mid x)=\\dfrac{e^{\\,w_k^{\\top}x+b_k}}{\\sum_{j=1}^{7} e^{\\,w_j^{\\top}x+b_j}}`" />
        <div class="mplain">Softmax turns the 7 scores into probabilities that sum to 1; the highest wins.</div>
      </div>
      <div class="mn">C = 10 (TF-IDF) or 1 (stylometric) · balanced class weights · never tuned</div>
    </div>
    <div class="repeat">
      <div><b>Split by article:</b> an article's texts (every source, paraphraser and round) are always on one side.</div>
      <div>5 folds × 5 shufflings (seed 6120) · each of the 7 datasets has its own classifiers · macro-F1 over 7 sources, chance {{ chance.toFixed(3) }}</div>
    </div>
  </div>
</template>

<style scoped>
.cp { position: absolute; inset: 0; }
.svg { position: absolute; left: 0; top: 0; }
.model { position: absolute; left: 150px; top: 282px; width: 760px; font-size: 20px; color: var(--ink); }
.mtitle { font-size: 17px; margin-bottom: 4px; }
.mtitle b { color: var(--gold); font-weight: 600; }
.mn { font-size: 13px; color: var(--ink3); margin-top: 4px; }
.mplain { font-size: 15px; color: var(--ink2); margin: 1px 0 2px; }
.repeat { position: absolute; left: 150px; top: 478px; width: 1060px; font-size: 15px; color: var(--ink2); line-height: 1.6; }
.repeat b { color: var(--ink); font-weight: 600; }
</style>
