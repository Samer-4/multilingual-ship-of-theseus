<script setup lang="ts">
// Slide 8: "rewriter takeover", full corpus, char n-grams, shared opening removed (full_rewriter_takeover.csv).
//   Left: share of texts whose true source is NOT OpenAI that the classifier attributes to OpenAI, per dataset:
//   originals (T0) vs ChatGPT T3.
//   Right: the same test for PaLM (share attributed to PaLM, true source not PaLM): no PaLM-specific takeover.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, DATASET_LABEL, PARAPHRASERS } from '../../theme/tokens'
import { results } from '../../data'
import { pct } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const T = results.rq2.takeover_full_T3
const ds: string[] = [...results.corpus.datasets].sort((a: string, b: string) => T.OpenAI[b].chatgpt - T.OpenAI[a].chatgpt)
const rows = [...ds, 'all'].map(d => ({ d, o: T.OpenAI[d].original as number, c: T.OpenAI[d].chatgpt as number }))
const BW = 520
const BX = 170
const RY = (i: number) => 40 + i * 44 + (i === rows.length - 1 ? 12 : 0)
const palm = [
  { k: 'original', label: 'Originals (T0)', v: T.PaLM.all.original as number, color: C.ivory },
  { k: 'palm', label: 'PaLM T3', v: T.PaLM.all.palm as number, color: PARAPHRASERS.palm.color },
  { k: 'dipper', label: 'Dipper T3', v: T.PaLM.all.dipper as number, color: PARAPHRASERS.dipper.color },
]
const PW = 260

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.bo'), { scaleX: 1, duration: 0.5, stagger: 0.04 }, 's0')
  tl.to(q('.vo, .lg-o'), { opacity: 1, duration: 0.3 }, 's0+=0.3')
  tl.addLabel('s1')
  tl.to(q('.bc'), { scaleX: 1, duration: 0.8, stagger: 0.06, ease: 'power3.out' }, 's1')
  tl.to(q('.vc, .lg-c'), { opacity: 1, duration: 0.3, stagger: 0.04 }, 's1+=0.5')
  tl.to(q('.cap1'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=1.0')
  tl.addLabel('s2')
  tl.to(q('.ph'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.pb'), { scaleX: 1, duration: 0.6, stagger: 0.12 }, 's2+=0.2')
  tl.to(q('.pv'), { opacity: 1, duration: 0.3, stagger: 0.12 }, 's2+=0.5')
  tl.to(q('.cap2'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=0.9')
  tl.addLabel('s3')
  tl.to(q('.cap1, .cap2'), { opacity: 0.35, duration: 0.4 }, 's3')
  tl.to(q('.question'), { opacity: 1, y: 0, duration: 0.9, ease: 'power3.out' }, 's3')
  tl.addLabel('s4')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.bo, .bc, .pb'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(q('.vo, .vc, .lg-o, .lg-c, .ph, .pv'), { opacity: 0 })
    gsap.set(q('.cap1, .cap2, .question'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <text x="64" y="10" font-size="14" letter-spacing="1.4" fill="#6f7d94">TEXTS ATTRIBUTED TO OPENAI · TRUE SOURCE NOT OPENAI</text>
    <g font-size="14" fill="#aab5c7">
      <g class="lg-o"><rect :x="BX" y="20" width="18" height="10" rx="2" :fill="C.ivory" /><text :x="BX + 24" y="30">originals</text></g>
      <g class="lg-c"><rect :x="BX + 120" y="20" width="18" height="10" rx="2" :fill="PARAPHRASERS.chatgpt.color" /><text :x="BX + 144" y="30">after 3 ChatGPT rewrites</text></g>
    </g>
    <line :x1="BX - 10" :x2="BX + BW + 50" :y1="RY(rows.length - 1) - 10" :y2="RY(rows.length - 1) - 10" :stroke="C.rule" />
    <g v-for="(r, i) in rows" :key="r.d" :transform="`translate(0,${RY(i)})`">
      <text x="64" y="23" font-size="15" :font-weight="r.d === 'all' ? 700 : 400" class="t-ink">{{ r.d === 'all' ? 'all 7' : (DATASET_LABEL[r.d] ?? r.d) }}</text>
      <rect class="bo" :x="BX" y="8" :width="r.o * BW" height="9" rx="2" :fill="C.ivory" />
      <text class="vo num" :x="BX + r.o * BW + 6" y="17" font-size="11.5" fill="#efe6d2">{{ pct(r.o) }}</text>
      <rect class="bc" :x="BX" y="20" :width="r.c * BW" height="13" rx="2" :fill="PARAPHRASERS.chatgpt.color" />
      <text class="vc num" :x="BX + r.c * BW + 6" y="32" font-size="13" fill="#eef1f6">{{ pct(r.c) }}</text>
    </g>
    <g transform="translate(170,462)"><g class="cap1">
      <text font-size="20" class="t-ink t-serif">In every dataset: a systematic relabelling, not noise</text>
    </g></g>

    <!-- PaLM check -->
    <g transform="translate(900,40)">
      <text class="ph" font-size="15" fill="#eef1f6">Does PaLM do the same?</text>
      <text class="ph" y="20" font-size="12.5" fill="#6f7d94">attributed to PaLM · true source not PaLM</text>
      <g v-for="(b, i) in palm" :key="b.k" :transform="`translate(0,${46 + i * 50})`">
        <text class="ph" y="12" font-size="14" fill="#aab5c7">{{ b.label }}</text>
        <rect class="ph" x="0" y="20" :width="PW" height="14" rx="2" :fill="C.grid" />
        <rect class="pb" x="0" y="20" :width="b.v * PW * 2" height="14" rx="2" :fill="b.color" />
        <text class="pv num" :x="b.v * PW * 2 + 8" y="32" font-size="14" fill="#eef1f6">{{ pct(b.v) }}</text>
      </g>
      <g transform="translate(0,228)"><g class="cap2">
        <text font-size="18" class="t-ink t-serif">No: Dipper rewrites look</text>
        <text y="23" font-size="18" class="t-ink t-serif">more like PaLM than PaLM's do</text>
        <text y="46" font-size="12.5" fill="#6f7d94">bars on a 0–50% scale</text>
      </g></g>
    </g>
    <g transform="translate(640,526)"><g class="question">
      <text text-anchor="middle" font-size="25" class="t-ink t-serif" font-style="italic">What if the original identity is not simply disappearing, but being replaced?</text>
    </g></g>
  </svg>
</template>
