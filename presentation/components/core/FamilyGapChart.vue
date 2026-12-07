<script setup lang="ts">
// Supplementary: round-trip translation vs English paraphrase on the SAME 178 XSum originals.
// Left: RQ1 retained at T3 (family means) with the paired-bootstrap gap CI. Right: RQ2 source macro-F1 at T3.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useStepTimeline } from '../../composables/useStepTimeline'
import { C } from '../../theme/tokens'
import { results } from '../../data'
import { linear } from '../../utils/chart'

const root = ref<SVGSVGElement>()
const rq1 = results.rq1.translation_vs_paraphrase_T3
const rq2 = results.rq2.family_gap_T3.filter((r: any) => r.ablation === 'opening_removed' && r.model !== 'length_only')
const MLAB: Record<string, string> = { tfidf_char: 'char n-grams', tfidf_word: 'word n-grams', stylometric: 'stylometric' }
const SX = linear([0, 1], [300, 700])
const RY = (i: number) => 40 + i * 44
const S2 = linear([0, 0.6], [900, 1200])
const R2 = (i: number) => 60 + i * 64

useStepTimeline(root, (tl) => {
  const q = (s: string) => root.value!.querySelectorAll(s)
  tl.to(q('.seg'), { scaleX: 1, duration: 0.7, stagger: 0.05, ease: 'power2.out' }, 's0')
  tl.to(q('.val'), { opacity: 1, duration: 0.3, stagger: 0.05 }, 's0+=0.4')
  tl.addLabel('s1')
}, {
  init: () => {
    gsap.set(root.value!.querySelectorAll('.seg'), { scaleX: 0, transformOrigin: '0% 50%' })
    gsap.set(root.value!.querySelectorAll('.val'), { opacity: 0 })
  },
})
</script>

<template>
  <svg ref="root" viewBox="0 0 1280 544" width="100%" height="100%">
    <text x="64" y="14" font-size="14" fill="#eef1f6">RQ1 · retained at T3</text>
    <g transform="translate(300,6)">
      <line x1="0" x2="18" y1="4" y2="4" :stroke="C.ivory" stroke-width="3" /><text x="24" y="8" font-size="12.5" fill="#aab5c7">translation (3 models)</text>
      <line x1="170" x2="188" y1="4" y2="4" :stroke="C.sky" stroke-width="3" stroke-dasharray="4 2" /><text x="194" y="8" font-size="12.5" fill="#aab5c7">paraphrase (4 models)</text>
    </g>
    <g v-for="(r, i) in rq1" :key="r.metric">
      <text x="280" :y="RY(i) + 9" text-anchor="end" font-size="14" class="t-ink">{{ r.metric }}</text>
      <rect class="seg" :x="SX(0)" :y="RY(i)" :width="SX(r.translation) - SX(0)" height="8" rx="2" :fill="C.ivory" />
      <rect class="seg" :x="SX(0)" :y="RY(i) + 11" :width="SX(r.paraphrase) - SX(0)" height="8" rx="2" :fill="C.sky" fill-opacity="0.75" />
      <text class="val num" :x="720" :y="RY(i) + 14" font-size="13" fill="#eef1f6">+{{ r.gap.toFixed(2) }} <tspan fill="#6f7d94">[{{ r.lo.toFixed(2) }}, {{ r.hi.toFixed(2) }}]</tspan></text>
    </g>
    <text x="900" y="14" font-size="14" fill="#eef1f6">RQ2 · source macro-F1 at T3</text>
    <g v-for="(r, i) in rq2" :key="r.model">
      <text x="900" :y="R2(i)" font-size="14" class="t-ink">{{ MLAB[r.model] }}</text>
      <rect class="seg" :x="S2(0)" :y="R2(i) + 10" :width="S2(r.translation) - S2(0)" height="10" rx="2" :fill="C.ivory" />
      <rect class="seg" :x="S2(0)" :y="R2(i) + 23" :width="S2(r.paraphrase) - S2(0)" height="10" rx="2" :fill="C.sky" fill-opacity="0.75" />
      <text class="val num" :x="S2(r.translation) + 6" :y="R2(i) + 19" font-size="12" fill="#eef1f6">{{ r.translation.toFixed(2) }}</text>
      <text class="val num" :x="S2(r.paraphrase) + 6" :y="R2(i) + 32" font-size="12" fill="#aab5c7">{{ r.paraphrase.toFixed(2) }}</text>
      <text class="val num" x="900" :y="R2(i) + 50" font-size="12" fill="#6f7d94">gap +{{ r.gap.toFixed(2) }} [{{ r.lo.toFixed(2) }}, {{ r.hi.toFixed(2) }}]</text>
    </g>
    <text x="64" y="420" font-size="13" fill="#aab5c7">Same 178 XSum originals (31 articles) that every translator and paraphraser completed. CIs: paired article bootstrap.</text>
    <text x="64" y="440" font-size="13" fill="#6f7d94">Translators: MADLAD-400-3B, NLLB-200-1.3B, Qwen3-4B (EN → ES → EN, Samer's runs). Word retention and style are not pooled (they need his texts).</text>
    <text x="64" y="460" font-size="13" fill="#6f7d94">RQ2 rows: shared opening removed. This comparison is narrow: one dataset, one language pair, greedy decoding.</text>
  </svg>
</template>
