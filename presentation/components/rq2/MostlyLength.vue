<script setup lang="ts">
// Slide 20: how much of the surviving source signal is text length. Full corpus, macro-F1 at T3 (originals at T0)
// for three classifiers on the same texts (full_scores.csv): char n-grams on the full text (shared opening removed),
// a length-only control, and char n-grams on every text cut to its first 50 words (ablation truncated_50).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C, PARA_ORDER, PARAPHRASERS } from '../../theme/tokens'
import { results, rq2Curve } from '../../data'
import { linear } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const chance = results.rq2.chance
const last = (p: any, model: string, ab: string) => { const c = rq2Curve(p, model, ab); return c[c.length - 1].f1 as number }
const rows = [
  { k: 'original', label: 'Originals (T0)', color: C.ivory },
  ...PARA_ORDER.map(p => ({ k: p, label: `${PARAPHRASERS[p].label} T3`, color: PARAPHRASERS[p].color })),
].map(r => ({
  ...r,
  full: last(r.k, 'tfidf_char', 'opening_removed'),
  len: last(r.k, 'length_only', 'opening_removed'),
  cut: last(r.k, 'tfidf_char', 'truncated_50'),
}))
const X = linear([0, 0.8], [250, 890])
const RY = (i: number) => 56 + i * 74
const H = 13
const others = rows.filter(r => ['chatgpt', 'palm', 'dipper'].includes(r.k)).map(r => r.cut)
const cutRange = `${Math.min(...others).toFixed(2)}–${Math.max(...others).toFixed(2)}`
const dipGain = rows.find(r => r.k === 'dipper')!.full - rows.find(r => r.k === 'dipper')!.len

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.b-full'), { scaleX: 1, duration: 0.7, stagger: 0.08, ease: 'power3.out' }, 's0')
  tl.to(q('.v-full, .lg-full'), { opacity: 1, duration: 0.3, stagger: 0.05 }, 's0+=0.4')
  tl.addLabel('s1')
  tl.to(q('.b-len'), { scaleX: 1, duration: 0.7, stagger: 0.08, ease: 'power3.out' }, 's1')
  tl.to(q('.v-len, .lg-len'), { opacity: 1, duration: 0.3, stagger: 0.05 }, 's1+=0.4')
  tl.to(q('.cap1'), { opacity: 1, y: 0, duration: 0.5 }, 's1+=0.8')
  tl.addLabel('s2')
  tl.to(q('.cap1'), { opacity: 0.4, duration: 0.4 }, 's2')
  tl.to(q('.b-cut'), { scaleX: 1, duration: 0.7, stagger: 0.08, ease: 'power3.out' }, 's2')
  tl.to(q('.v-cut, .lg-cut'), { opacity: 1, duration: 0.3, stagger: 0.05 }, 's2+=0.4')
  tl.to(q('.cap2'), { opacity: 1, y: 0, duration: 0.5 }, 's2+=0.8')
  tl.addLabel('s3')
}, {
  init: () => {
    const q = (s: string) => root.value!.querySelectorAll(s)
    gsap.set(q('.b-full, .b-len, .b-cut'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(q('.v-full, .v-len, .v-cut, .lg-full, .lg-len, .lg-cut'), { opacity: 0 })
    gsap.set(q('.cap1, .cap2'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <!-- legend -->
    <g font-size="14" fill="#aab5c7">
      <g class="lg-full"><rect x="250" y="4" width="22" height="12" rx="2" :fill="C.ink2" /><text x="280" y="15">full text</text></g>
      <g class="lg-len"><rect x="380" y="4" width="22" height="12" rx="2" fill="none" :stroke="C.ink2" stroke-width="1.5" stroke-dasharray="3 2" /><text x="410" y="15">length only</text></g>
      <g class="lg-cut"><rect x="530" y="4" width="22" height="12" rx="2" :fill="C.ink2" fill-opacity="0.4" /><text x="560" y="15">cut to 50 words</text></g>
    </g>
    <line v-for="v in [0, 0.2, 0.4, 0.6, 0.8]" :key="v" class="gridline" :x1="X(v)" :x2="X(v)" y1="34" :y2="RY(4) + 50" />
    <text v-for="v in [0, 0.2, 0.4, 0.6, 0.8]" :key="`t${v}`" :x="X(v)" :y="RY(4) + 68" text-anchor="middle" font-size="12" class="num">{{ v.toFixed(1) }}</text>
    <text :x="X(0.4)" :y="RY(4) + 88" text-anchor="middle" font-size="13" fill="#6f7d94">source macro-F1</text>
    <line :x1="X(chance)" :x2="X(chance)" y1="36" :y2="RY(4) + 50" :stroke="C.ink3" stroke-dasharray="5 5" />
    <text :x="X(chance)" y="30" text-anchor="middle" font-size="12" fill="#6f7d94">chance</text>
    <g v-for="(r, i) in rows" :key="r.k">
      <text x="64" :y="RY(i) + 22" font-size="16" class="t-ink">{{ r.label }}</text>
      <rect class="b-full" :x="X(0)" :y="RY(i)" :width="X(r.full) - X(0)" :height="H" rx="2" :fill="r.color" />
      <text class="v-full num" :x="X(r.full) + 6" :y="RY(i) + 11" font-size="12.5" fill="#eef1f6">{{ r.full.toFixed(2) }}</text>
      <rect class="b-len" :x="X(0)" :y="RY(i) + H + 3" :width="X(r.len) - X(0)" :height="H" rx="2" fill="none" :stroke="r.color" stroke-width="1.5" stroke-dasharray="3 2" />
      <text class="v-len num" :x="X(r.len) + 6" :y="RY(i) + 2 * H + 1" font-size="12.5" fill="#aab5c7">{{ r.len.toFixed(2) }}</text>
      <rect class="b-cut" :x="X(0)" :y="RY(i) + 2 * (H + 3)" :width="X(r.cut) - X(0)" :height="H" rx="2" :fill="r.color" fill-opacity="0.4" />
      <text class="v-cut num" :x="X(r.cut) + 6" :y="RY(i) + 3 * H + 7" font-size="12.5" fill="#aab5c7">{{ r.cut.toFixed(2) }}</text>
    </g>
    <g transform="translate(960,90)"><g class="cap1">
      <text font-size="20" class="t-ink t-serif">Length alone gets</text>
      <text y="26" font-size="20" class="t-ink t-serif">most of the way</text>
      <text y="52" font-size="14" fill="#aab5c7">For Dipper the text adds</text>
      <text y="70" font-size="14" fill="#aab5c7">nothing: gain {{ Math.abs(dipGain) < 0.005 ? '0.00' : dipGain.toFixed(2) }} at T3</text>
    </g></g>
    <g transform="translate(960,260)"><g class="cap2">
      <text font-size="20" class="t-ink t-serif">Cut to 50 words, only</text>
      <text y="26" font-size="20" class="t-ink t-serif">Pegasus keeps a clear signal</text>
      <text y="52" font-size="14" fill="#aab5c7">ChatGPT, PaLM and Dipper fall to</text>
      <text y="70" font-size="14" fill="#aab5c7">{{ cutRange }}, near chance ({{ chance.toFixed(2) }})</text>
    </g></g>
  </svg>
</template>
